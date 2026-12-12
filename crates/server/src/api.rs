//! REST routes under `/api` (see the table in `tobor_model::protocol`).
//!
//! Every error is a non-2xx status with an [`ApiError`] JSON body, including
//! malformed request bodies and unknown `/api` paths.

use crate::runs::same_body;
use crate::state::AppState;
use crate::store::{Collection, Spec, check_id};
use axum::body::Bytes;
use axum::extract::{DefaultBodyLimit, Path, RawQuery, State};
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
        .route("/runs/{id}/config", axum::routing::put(put_run_config))
        .route("/search-defaults", get(search_defaults))
        .route("/searches", get(list_searches))
        .route("/searches/{id}", get(get_search).delete(delete_search))
        .route("/searches/{id}/bodies/{body}/adopt", axum::routing::post(adopt_body))
        .route("/searches/{id}/bodies/{body}/revert", axum::routing::post(revert_body))
        .route("/searches/{id}/config", axum::routing::put(put_search_config))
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

/// Shared PUT checks: parse, id checks, validation (errors block, warnings
/// do not). Returns the spec to save.
fn checked_spec<T: InLibrary>(id: &str, body: &Bytes, validate: fn(&T) -> Vec<Issue>) -> ApiResult<T> {
    checked_id(id)?;
    let spec: T = parse_body(body)?;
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
    Ok(spec)
}

/// Shared PUT logic: [`checked_spec`], then an atomic save. Returns the
/// saved spec.
async fn put_spec<T: InLibrary>(
    state: AppState,
    id: String,
    body: Bytes,
    validate: fn(&T) -> Vec<Issue>,
) -> ApiResult<Json<T>> {
    let spec = Arc::new(checked_spec::<T>(&id, &body, validate)?);
    let s2 = spec.clone();
    blocking(move || T::collection(&state).put(&s2)).await?;
    Ok(Json(Arc::unwrap_or_clone(spec)))
}

/// True if the raw query string sets `reset` to `true` (or `1`).
fn wants_reset(query: Option<&str>) -> bool {
    query.unwrap_or("").split('&').any(|kv| {
        let (k, v) = kv.split_once('=').unwrap_or((kv, ""));
        k == "reset" && (v == "true" || v == "1")
    })
}

/// What robot `id` has: its brain and its body search (each at most one
/// under the rules; lists so everything is cleared) (blocking).
struct Owned {
    brains: Vec<tobor_model::RunSummary>,
    searches: Vec<tobor_model::SearchInfo>,
}

impl Owned {
    fn read(state: &AppState, id: &str) -> std::io::Result<Owned> {
        Ok(Owned {
            brains: state.runs.brains_of(id)?,
            searches: state.searches.searches_of(id)?,
        })
    }

    fn is_empty(&self) -> bool {
        self.brains.is_empty() && self.searches.is_empty()
    }

    /// 409 if the brain trains or the search runs (paused counts). The
    /// search first: a brain that is body 0 trains only through it.
    fn check_idle(&self, state: &AppState, name: &str, doing: &str) -> ApiResult<()> {
        if self.searches.iter().any(|s| state.searches.is_active(&s.id)) {
            return Err(ApiErr::new(
                StatusCode::CONFLICT,
                format!("{name}'s body search is running; stop it before {doing}."),
            ));
        }
        if self.brains.iter().any(|b| state.runs.is_active(&b.id)) {
            return Err(ApiErr::new(
                StatusCode::CONFLICT,
                format!("{name}'s brain is training; stop it before {doing}."),
            ));
        }
        Ok(())
    }

    /// Deletes the brain and the search; the caller holds the lifecycle
    /// lock and has called [`Self::check_idle`] (blocking). The search goes
    /// first and takes body 0's run, which is the brain, with it; deleting
    /// an already deleted run is a no-op.
    fn remove(&self, state: &AppState) -> std::io::Result<()> {
        for s in &self.searches {
            state.searches.remove(&s.id)?;
        }
        for b in &self.brains {
            state.runs.remove_dir(&b.id)?;
        }
        Ok(())
    }

    /// "a brain (12 generations) and a body search".
    fn describe(&self) -> String {
        let brain = self
            .brains
            .first()
            .map(|b| format!("a brain ({})", crate::runs::generations_text(b.generation)));
        let search = (!self.searches.is_empty()).then(|| "a body search".to_string());
        match (brain, search) {
            (Some(b), Some(s)) => format!("{b} and {s}"),
            (Some(b), None) => b,
            (None, Some(s)) => s,
            (None, None) => "nothing".into(),
        }
    }
}

/// `PUT /robots/{id}` (see the REST table): a body change under a brain or
/// a search needs `reset=true`; a change of name only also renames the
/// robot's brain and search in their summaries.
async fn put_robot(
    State(state): State<AppState>,
    Path(id): Path<String>,
    RawQuery(query): RawQuery,
    body: Bytes,
) -> ApiResult<Json<RobotSpec>> {
    let spec = checked_spec::<RobotSpec>(&id, &body, validate_robot)?;
    let reset = wants_reset(query.as_deref());
    let before = robot_runs(&state, &id).await;
    // Nothing starts, stops or deletes runs and searches meanwhile.
    let lifecycle = state.runs.lifecycle().await;
    let st = state.clone();
    let id2 = id.clone();
    let (old, owned) = blocking(move || Ok((st.library.robots.get(&id2)?, Owned::read(&st, &id2)?))).await?;
    let renamed = match &old {
        Some(old) if !same_body(old, &spec) && !owned.is_empty() => {
            owned.check_idle(&state, &old.name, "changing the body")?;
            if !reset {
                return Err(ApiErr::new(
                    StatusCode::CONFLICT,
                    format!(
                        "{} has {} for its current body. Save the change as a new robot, or save it and reset (reset=true), which deletes them.",
                        old.name,
                        owned.describe()
                    ),
                ));
            }
            let st = state.clone();
            blocking(move || owned.remove(&st)).await?;
            false
        }
        Some(old) => same_body(old, &spec) && old.name != spec.name,
        None => false,
    };
    let spec = Arc::new(spec);
    let s2 = spec.clone();
    let st = state.clone();
    blocking(move || st.library.robots.put(&s2)).await?;
    if renamed {
        let st = state.clone();
        let (id2, name) = (id.clone(), spec.name.clone());
        let skipped = blocking(move || {
            st.runs.rename_brain(&id2, &name);
            Ok(st.searches.rename_design(&id2, &name))
        })
        .await?;
        for s in skipped {
            eprintln!(
                "tobor-server: body search {s} is running; it keeps its robot's old name until it is renamed again"
            );
        }
    }
    drop(lifecycle);
    notify_robot(&state, id, before).await;
    Ok(Json(Arc::unwrap_or_clone(spec)))
}

/// `DELETE /robots/{id}`: the robot, its brain and its body search.
async fn delete_robot(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    checked_id(&id)?;
    let before = robot_runs(&state, &id).await;
    let lifecycle = state.runs.lifecycle().await;
    let st = state.clone();
    let id2 = id.clone();
    let (robot, owned) = blocking(move || Ok((st.library.robots.get(&id2)?, Owned::read(&st, &id2)?))).await?;
    let Some(robot) = robot else {
        return Err(not_found_spec::<RobotSpec>(&id));
    };
    owned.check_idle(&state, &robot.name, "deleting the robot")?;
    let st = state.clone();
    let id2 = id.clone();
    blocking(move || {
        owned.remove(&st)?;
        st.library.robots.delete(&id2)
    })
    .await?;
    drop(lifecycle);
    notify_robot(&state, id, before).await;
    Ok(StatusCode::NO_CONTENT)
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

/// "Reset brain": an ordinary run, or body 0's run of a body search with
/// the whole search (see `SearchManager::reset_brain`).
async fn delete_run(
    State(state): State<AppState>,
    Path(id): Path<String>,
) -> ApiResult<StatusCode> {
    checked_id(&id)?;
    match state.searches.reset_brain(&id).await {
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

/// A refusal of new settings: 400 with the issues.
fn bad_settings(e: crate::runs::OpError) -> ApiErr {
    ApiErr {
        status: StatusCode::BAD_REQUEST,
        body: ApiError {
            message: e.message,
            issues: e.issues,
        },
    }
}

/// `PUT /runs/{id}/config`: new settings for a brain without a search (see
/// "Changing the settings" in `tobor_model::protocol`). 404 unknown run,
/// 409 for a body of a search, 400 with the issues for invalid settings or
/// a changed fixed one.
async fn put_run_config(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: Bytes,
) -> ApiResult<Json<tobor_model::RunDetail>> {
    use crate::runs::ConfigError;
    checked_id(&id)?;
    let config: TrainConfig = parse_body(&body)?;
    let st = state.clone();
    let library = blocking(move || st.library.courses.list()).await?;
    match state.runs.set_config(&id, config, library).await {
        Ok(d) => Ok(Json(d)),
        Err(ConfigError::Unknown(e)) => Err(ApiErr::new(StatusCode::NOT_FOUND, e.message)),
        Err(ConfigError::Search(e)) => Err(ApiErr::new(StatusCode::CONFLICT, e.message)),
        Err(ConfigError::Refused(e)) => Err(bad_settings(e)),
    }
}

/// `PUT /searches/{id}/config`: new settings for a search and the training
/// of its bodies. 404 unknown search, 409 while it is being discarded, 400
/// with the issues for invalid settings or a changed fixed one.
async fn put_search_config(
    State(state): State<AppState>,
    Path(id): Path<String>,
    body: Bytes,
) -> ApiResult<Json<tobor_model::SearchDetail>> {
    use crate::searches::SettingsError;
    checked_id(&id)?;
    let settings: tobor_model::SearchSettings = parse_body(&body)?;
    let st = state.clone();
    let library = blocking(move || st.library.courses.list()).await?;
    match state.searches.set_settings(&id, settings, library).await {
        Ok(d) => Ok(Json(d)),
        Err(SettingsError::Unknown(e)) => Err(ApiErr::new(StatusCode::NOT_FOUND, e.message)),
        Err(SettingsError::Discarding(e)) => Err(ApiErr::new(StatusCode::CONFLICT, e.message)),
        Err(SettingsError::Refused(e)) => Err(bad_settings(e)),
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

/// Adopts a changed body ("Save as", see `AdoptResponse`). The new robot
/// joins the library and the new run is broadcast like any run.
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

/// Reverts a stopped search to one of its bodies (see "Reverting to a body"
/// in `tobor_model::search`): no request body, answers with the search as
/// it now is. 404 unknown search or body, 409 while the search is running
/// or paused, 400 for a body that cannot be reverted to.
async fn revert_body(
    State(state): State<AppState>,
    Path((id, body)): Path<(String, u32)>,
) -> ApiResult<Json<tobor_model::SearchDetail>> {
    use crate::searches::RevertError;
    checked_id(&id)?;
    match state.searches.revert(&id, body).await {
        Ok(d) => Ok(Json(d)),
        Err(RevertError::Unknown(e)) => Err(ApiErr::new(StatusCode::NOT_FOUND, e.message)),
        Err(RevertError::Active(e)) => Err(ApiErr::new(StatusCode::CONFLICT, e.message)),
        Err(RevertError::Refused(e)) => Err(ApiErr::new(StatusCode::BAD_REQUEST, e.message)),
    }
}
