// A minimal RFC 6455 WebSocket server on top of node:http, enough for the mock
// (text + binary messages, ping/pong, close). No dependencies.
import { createHash } from "node:crypto";
import type { IncomingMessage } from "node:http";
import type { Duplex } from "node:stream";

const GUID = "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";

export interface MockSocket {
  sendText(s: string): void;
  sendBinary(b: ArrayBuffer | Uint8Array): void;
  close(): void;
  readonly open: boolean;
  onText: (s: string) => void;
  onClose: () => void;
}

function frame(opcode: number, payload: Buffer): Buffer {
  const len = payload.length;
  let head: Buffer;
  if (len < 126) {
    head = Buffer.alloc(2);
    head[1] = len;
  } else if (len < 65536) {
    head = Buffer.alloc(4);
    head[1] = 126;
    head.writeUInt16BE(len, 2);
  } else {
    head = Buffer.alloc(10);
    head[1] = 127;
    head.writeBigUInt64BE(BigInt(len), 2);
  }
  head[0] = 0x80 | opcode;
  return Buffer.concat([head, payload]);
}

/** Complete the handshake for an `upgrade` request and return the socket wrapper. */
export function acceptWebSocket(req: IncomingMessage, socket: Duplex): MockSocket | null {
  const key = req.headers["sec-websocket-key"];
  if (typeof key !== "string") {
    socket.destroy();
    return null;
  }
  const accept = createHash("sha1").update(key + GUID).digest("base64");
  socket.write(["HTTP/1.1 101 Switching Protocols", "Upgrade: websocket", "Connection: Upgrade", `Sec-WebSocket-Accept: ${accept}`, "", ""].join("\r\n"));

  let open = true;
  let buf = Buffer.alloc(0);
  let fragments: Buffer[] = [];
  let fragOpcode = 0;

  const ws: MockSocket = {
    get open() {
      return open;
    },
    sendText(s) {
      if (open) socket.write(frame(1, Buffer.from(s, "utf8")));
    },
    sendBinary(b) {
      if (open) socket.write(frame(2, Buffer.from(b instanceof Uint8Array ? b : new Uint8Array(b))));
    },
    close() {
      if (!open) return;
      open = false;
      try {
        socket.write(frame(8, Buffer.alloc(0)));
      } catch {
        /* ignore */
      }
      socket.end();
      ws.onClose();
    },
    onText: () => {},
    onClose: () => {},
  };

  const shutdown = () => {
    if (!open) return;
    open = false;
    ws.onClose();
  };

  socket.on("data", (chunk: Buffer) => {
    buf = Buffer.concat([buf, chunk]);
    for (;;) {
      if (buf.length < 2) return;
      const fin = (buf[0] & 0x80) !== 0;
      const opcode = buf[0] & 0x0f;
      const masked = (buf[1] & 0x80) !== 0;
      let len = buf[1] & 0x7f;
      let off = 2;
      if (len === 126) {
        if (buf.length < 4) return;
        len = buf.readUInt16BE(2);
        off = 4;
      } else if (len === 127) {
        if (buf.length < 10) return;
        len = Number(buf.readBigUInt64BE(2));
        off = 10;
      }
      const maskOff = off;
      if (masked) off += 4;
      if (buf.length < off + len) return;
      const payload = Buffer.from(buf.subarray(off, off + len));
      if (masked) for (let i = 0; i < len; i++) payload[i] ^= buf[maskOff + (i & 3)];
      buf = buf.subarray(off + len);

      if (opcode === 8) {
        ws.close();
        return;
      }
      if (opcode === 9) {
        socket.write(frame(10, payload));
        continue;
      }
      if (opcode === 10) continue;
      if (opcode === 0) fragments.push(payload);
      else {
        fragOpcode = opcode;
        fragments = [payload];
      }
      if (!fin) continue;
      const whole = Buffer.concat(fragments);
      fragments = [];
      if (fragOpcode === 1) {
        try {
          ws.onText(whole.toString("utf8"));
        } catch (e) {
          console.error("mock: handler error", e);
        }
      }
    }
  });
  socket.on("close", shutdown);
  socket.on("error", shutdown);
  return ws;
}
