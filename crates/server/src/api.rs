//! REST routes under `/api` (see the table in `tobor_model::protocol`).
//!
//! Every error is a non-2xx status with an [`ApiError`] JSON body, including
//! malformed request bodies and unknown `/api` paths.

use crate::state::AppState;
use crate::store::{Collection, Spec, check_id};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, State};
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::get;
use axum::{Json, Router};
use serde::de::DeserializeOwned;
use std::sync::Arc;
use tobor_model::{
    ApiError, BodyPlan, BodyPlanRequest, BodyTuning, CourseSpec, GenParams, Issue, ReinforcementConfig, RobotSpec,
    Severity, TrainConfig, validate_course, validate_robot,
};

/// Largest accepted request body (a maximal course is well under this).
pub const MAX_BODY_BYTES: usize = 16 * 1024 * 1024;

/// An error response: status plus [`ApiError`] body.
#[derive(Debug)]
pub struct ApiErr {
    pub status: StatusCode,
    pub body: ApiError,
}

impl ApiErr {
    pub fn new(status: StatusCode, message: impl Into<String>) -> ApiErr {
        ApiErr {
            status,
            body: ApiError {
                message: message.into(),
                issues: Vec::new(),
            },
        }
    }

    pub fn invalid(message: impl Into<String>, issues: Vec<Issue>) -> ApiErr {
        ApiErr {
            status: StatusCode::UNPROCESSABLE_ENTITY,
            body: ApiError {
                message: message.into(),
                issues,
            },
        }
    }

    fn internal(e: impl std::fmt::Display) -> ApiErr {
        eprintln!("tobor-server: internal error: {e}");
        ApiErr::new(StatusCode::INTERNAL_SERVER_ERROR, format!("Server error: {e}"))
    }
}

impl IntoResponse for ApiErr {
    fn into_response(self) -> Response {
        (self.status, Json(self.body)).into_response()
    }
}

type ApiResult<T> = Result<T, ApiErr>;

pub fn router() -> Router<AppState> {
    Router::new()
        .route("/robots", get(list::<RobotSpec>))
        .route(
            "/robots/{id}",
            get(get_one::<RobotSpec>)
                .put(put_robot)
                .delete(delete_robot),
        )
        .route("/courses", get(list::<CourseSpec>))
        .route(
            "/courses/{id}",
            get(get_one::<CourseSpec>)
                .put(put_course)
                .delete(delete_course),
        )
        .route("/generate-course", axum::routing::post(generate_course))
        .route("/train-defaults", get(train_defaults))
        .route("/body-defaults", get(body_defaults))
        .route("/reinforcement-defaults", get(reinforcement_defaults))
        .route("/body-plan", axum::routing::post(body_plan))
        .route("/runs", get(list_runs))
        .route("/runs/{id}", get(get_run).delete(delete_run))
        .route("/runs/{id}/benchmark", axum::routing::post(benchmark_run))
        .route("/search-defaults", get(search_defaults))
        .route("/searches", get(list_searches))
        .route("/searches/{id}", get(get_search).delete(delete_search))
        .route("/searches/{id}/bodies/{body}/adopt", axum::routing::post(adopt_body))
        .fallback(not_found)
        .layer(DefaultBodyLimit::max(MAX_BODY_BYTES))
}

async fn not_found() -> ApiErr {
    ApiErr::new(StatusCode::NOT_FOUND, "No such API endpoint.")
}

/// Runs blocking file I/O off the async workers.
async fn blocking<T: Send + 'static>(
    f: impl FnOnce() -> std::io::Result<T> + Send + 'static,
) -> ApiResult<T> {
    match tokio::task::spawn_blocking(f).await {
        Ok(Ok(v)) => Ok(v),
        Ok(Err(e)) => Err(ApiErr::internal(e)),
        Err(e) => Err(ApiErr::internal(e)),
    }
}

fn parse_body<T: DeserializeOwned>(body: &Bytes) -> ApiResult<T> {
    serde_json::from_slice(body)
        .map_err(|e| ApiErr::new(StatusCode::BAD_REQUEST, format!("Invalid request body: {e}")))
}

fn checked_id(id: &str) -> ApiResult<()> {
    if check_id(id) {
        Ok(())
    } else {
        Err(ApiErr::new(
            StatusCode::BAD_REQUEST,
            "Invalid id: use 1 to 64 letters, digits, '-' or '_'.",
        ))
    }
}

trait InLibrary: Spec {
    fn collection(state: &AppState) -> &Collection<Self>;
}

impl InLibrary for RobotSpec {
    fn collection(state: &AppState) -> &Collection<Self> {
        &state.library.robots
    }
}

impl InLibrary for CourseSpec {
    fn collection(state: &AppState) -> &Collection<Self> {
        &state.library.courses
    }
}

fn not_found_spec<T: Spec>(id: &str) -> ApiErr {
    ApiErr::new(StatusCode::NOT_FOUND, format!("No {} with id \"{id}\".", T::NOUN))
}

async fn list<T: InLibrary>(State(state): State<AppState>) -> ApiResult<Json<Vec<T>>> {
    blocking(move || T::collection(&state).list()).await.map(Json)
}

async fn get_one<T: InLibrary>(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<T>> {
    checked_id(&id)?;
    let id2 = id.clone();
    match blocking(move || T::collection(&state).get(&id2)).await? {
        Some(spec) => Ok(Json(spec)),
        None => Err(not_found_spec::<T>(&id)),
    }
}

async fn delete_one<T: InLibrary>(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    checked_id(&id)?;
    let id2 = id.clone();
    if blocking(move || T::collection(&state).delete(&id2)).await? {
        Ok(StatusCode::NO_CONTENT)
    } else {
        Err(not_found_spec::<T>(&id))
    }
}

/// Shared PUT logic: parse, id checks, validation (errors block, warnings do
/// not), atomic save. Returns the saved spec.
async fn put_spec<T: InLibrary>(
    state: AppState,
    id: String,
    body: Bytes,
    validate: fn(&T) -> Vec<Issue>,
) -> ApiResult<Json<T>> {
    checked_id(&id)?;
    let spec: T = parse_body(&body)?;
    if spec.id() != id {
        return Err(ApiErr::new(
            StatusCode::BAD_REQUEST,
            format!(
                "The {}'s id \"{}\" does not match the URL id \"{id}\".",
                T::NOUN,
                spec.id()
            ),
        ));
    }
    let errors: Vec<Issue> = validate(&spec)
        .into_iter()
        .filter(|i| i.severity == Severity::Error)
        .collect();
    if !errors.is_empty() {
        return Err(ApiErr::invalid(
            format!("The {} is not valid.", T::NOUN),
            errors,
        ));
    }
    let spec = Arc::new(spec);
    let s2 = spec.clone();
    blocking(move || T::collection(&state).put(&s2)).await?;
    Ok(Json(Arc::unwrap_or_clone(spec)))
}

async fn put_robot(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: Bytes,
) -> ApiResult<Json<RobotSpec>> {
    let before = robot_runs(&state, &id).await;
    let saved = put_spec(state.clone(), id.clone(), body, validate_robot).await?;
    notify_robot(&state, id, before).await;
    Ok(saved)
}

async fn delete_robot(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    let before = robot_runs(&state, &id).await;
    let r = delete_one::<RobotSpec>(State(state.clone()), Path(id.clone())).await?;
    notify_robot(&state, id, before).await;
    Ok(r)
}

/// Reported summaries of robot `id`'s runs before a change (empty if the id
/// is unusable or the runs cannot be listed).
async fn robot_runs(state: &AppState, id: &str) -> Vec<tobor_model::RunSummary> {
    if !check_id(id) {
        return Vec::new();
    }
    let st = state.clone();
    let id = id.to_string();
    blocking(move || st.runs.robot_runs(&id)).await.unwrap_or_default()
}

/// After a robot is saved or deleted: a `RunUpdate` for each of its runs
/// whose `robot_current` changed.
async fn notify_robot(state: &AppState, id: String, before: Vec<tobor_model::RunSummary>) {
    let st = state.clone();
    let _ = tokio::task::spawn_blocking(move || st.runs.robot_changed(&id, &before)).await;
}

async fn put_course(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: Bytes,
) -> ApiResult<Json<CourseSpec>> {
    let saved = put_spec(state.clone(), id, body, validate_course).await?;
    notify_library(&state).await;
    Ok(saved)
}

async fn delete_course(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    let r = delete_one::<CourseSpec>(State(state.clone()), Path(id)).await?;
    notify_library(&state).await;
    Ok(r)
}

async fn generate_course(body: Bytes) -> ApiResult<Json<CourseSpec>> {
    let params: GenParams = parse_body(&body)?;
    if !(params.difficulty.is_finite() && params.scale.is_finite() && params.length.is_finite()) {
        return Err(ApiErr::new(
            StatusCode::BAD_REQUEST,
            "Generator parameters must be finite numbers.",
        ));
    }
    // The generator is pure, total and fast, but keep it off the async workers.
    let course = tokio::task::spawn_blocking(move || tobor_terrain::generate(&params))
        .await
        .map_err(ApiErr::internal)?;
    Ok(Json(course))
}

async fn train_defaults() -> Json<TrainConfig> {
    Json(TrainConfig::default())
}

async fn body_defaults() -> Json<BodyTuning> {
    Json(BodyTuning::default())
}

/// The starting values for `Learner::Reinforcement`.
async fn reinforcement_defaults() -> Json<ReinforcementConfig> {
    Json(ReinforcementConfig::default())
}

/// What a tuning would change on a robot. The robot must be valid (422 with
/// its errors otherwise); any tuning is answered (switched-off kinds and
/// locks simply give fewer values).
async fn body_plan(body: Bytes) -> ApiResult<Json<BodyPlan>> {
    let req: BodyPlanRequest = parse_body(&body)?;
    let errors: Vec<Issue> = validate_robot(&req.robot)
        .into_iter()
        .filter(|i| i.severity == Severity::Error)
        .collect();
    if !errors.is_empty() {
        return Err(ApiErr::invalid("The robot is not valid.", errors));
    }
    let plan = tokio::task::spawn_blocking(move || tobor_morph::plan(&req))
        .await
        .map_err(ApiErr::internal)?;
    Ok(Json(plan))
}

async fn list_runs(State(state): State<AppState>) -> ApiResult<Json<Vec<tobor_model::RunSummary>>> {
    blocking(move || state.runs.list()).await.map(Json)
}

async fn get_run(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<tobor_model::RunDetail>> {
    checked_id(&id)?;
    let id2 = id.clone();
    match blocking(move || state.runs.detail(&id2)).await? {
        Some(d) => Ok(Json(d)),
        None => Err(ApiErr::new(
            StatusCode::NOT_FOUND,
            format!("No run with id \"{id}\"."),
        )),
    }
}

async fn delete_run(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    checked_id(&id)?;
    match state.runs.delete(&id).await {
        Ok(true) => Ok(StatusCode::NO_CONTENT),
        Ok(false) => Err(ApiErr::new(
            StatusCode::NOT_FOUND,
            format!("No run with id \"{id}\"."),
        )),
        Err(e) => Err(ApiErr::new(StatusCode::CONFLICT, e.message)),
    }
}

/// `POST /runs/{id}/benchmark`: the run's newest saved brain on the
/// standard test, kept in its summary. 404 unknown run, 409 while it trains.
async fn benchmark_run(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<tobor_model::RunSummary>> {
    checked_id(&id)?;
    match state.runs.benchmark(&id).await {
        Ok(Some(s)) => Ok(Json(s)),
        Ok(None) => Err(ApiErr::new(
            StatusCode::NOT_FOUND,
            format!("No run with id \"{id}\"."),
        )),
        Err((true, e)) => Err(ApiErr::new(StatusCode::CONFLICT, e.message)),
        Err((false, e)) => Err(ApiErr::new(StatusCode::BAD_REQUEST, e.message)),
    }
}

/// After a course is saved or deleted: hand the active run the new library.
async fn notify_library(state: &AppState) {
    if state.runs.active_summary().is_none() && state.runs.active_search().is_none() {
        return;
    }
    let st = state.clone();
    if let Ok(courses) = blocking(move || st.library.courses.list()).await {
        state.searches.library_changed(courses.clone());
        state.runs.library_changed(courses);
    }
}

async fn search_defaults() -> Json<tobor_model::BodySearchConfig> {
    Json(tobor_model::BodySearchConfig::default())
}

async fn list_searches(State(state): State<AppState>) -> ApiResult<Json<Vec<tobor_model::SearchInfo>>> {
    blocking(move || state.searches.list()).await.map(Json)
}

async fn get_search(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<Json<tobor_model::SearchDetail>> {
    checked_id(&id)?;
    let id2 = id.clone();
    match blocking(move || state.searches.detail(&id2)).await? {
        Some(d) => Ok(Json(d)),
        None => Err(ApiErr::new(StatusCode::NOT_FOUND, format!("No body search with id \"{id}\"."))),
    }
}

async fn delete_search(State(state): State<AppState>, Path(id): Path<String>) -> ApiResult<StatusCode> {
    checked_id(&id)?;
    match state.searches.delete(&id).await {
        Ok(true) => Ok(StatusCode::NO_CONTENT),
        Ok(false) => Err(ApiErr::new(StatusCode::NOT_FOUND, format!("No body search with id \"{id}\"."))),
        Err(e) => Err(ApiErr::new(StatusCode::CONFLICT, e.message)),
    }
}

/// Adopts a body (see `AdoptResponse`). The new robot (if any) joins the
/// library and the new run is broadcast like any run.
async fn adopt_body(
    State(state): State<AppState>,
    Path((id, body)): Path<(String, u32)>,
    raw: Bytes,
) -> ApiResult<Json<tobor_model::AdoptResponse>> {
    checked_id(&id)?;
    let req: tobor_model::AdoptRequest = parse_body(&raw)?;
    match state.searches.adopt(&id, body, req.name).await {
        Ok(r) => Ok(Json(r)),
        Err(e) if e.message.starts_with("No body search") => Err(ApiErr::new(StatusCode::NOT_FOUND, e.message)),
        Err(e) if !e.issues.is_empty() => Err(ApiErr::invalid(e.message, e.issues)),
        Err(e) => Err(ApiErr::new(StatusCode::BAD_REQUEST, e.message)),
    }
}