// Start backend (FastAPI :8000), frontend (Vite :5173) and MLflow UI (:5000) together.
// Usage: npm run dev   (Ctrl+C stops both)
import { spawn } from "node:child_process";
import { fileURLToPath } from "node:url";
import path from "node:path";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const python = process.env.PYTHON || (process.platform === "win32" ? "python" : "python3");

const procs = [
  {
    name: "backend ",
    color: "\x1b[36m",
    cmd: python,
    args: ["-m", "uvicorn", "api.app:app", "--reload", "--host", "127.0.0.1", "--port", "8000"],
    cwd: path.join(root, "cv-platform-backend"),
  },
  {
    name: "frontend",
    color: "\x1b[35m",
    cmd: "npm",
    args: ["run", "dev"],
    cwd: path.join(root, "cv-platform-frontend"),
  },
  {
    // Serves the same ./mlruns folder the backend writes to (cv-platform-backend/mlruns)
    name: "mlflow  ",
    color: "\x1b[33m",
    cmd: python,
    args: ["-m", "mlflow", "ui", "--backend-store-uri", "./mlruns", "--host", "127.0.0.1", "--port", "5000"],
    cwd: path.join(root, "cv-platform-backend"),
  },
];

const children = procs.map(({ name, color, cmd, args, cwd }) => {
  const child = spawn(cmd, args, { cwd, shell: process.platform === "win32", env: process.env });
  const prefix = `${color}[${name}]\x1b[0m `;
  const pipe = (stream, out) =>
    stream.on("data", (buf) =>
      buf.toString().split(/\r?\n/).filter(Boolean).forEach((line) => out.write(prefix + line + "\n")),
    );
  pipe(child.stdout, process.stdout);
  pipe(child.stderr, process.stderr);
  child.on("exit", (code) => {
    console.log(`${prefix}exited with code ${code}`);
    shutdown(code ?? 0);
  });
  return child;
});

let stopping = false;
function shutdown(code) {
  if (stopping) return;
  stopping = true;
  for (const c of children) {
    if (c.exitCode === null) {
      if (process.platform === "win32") spawn("taskkill", ["/pid", String(c.pid), "/T", "/F"]);
      else c.kill("SIGTERM");
    }
  }
  setTimeout(() => process.exit(code), 500);
}
process.on("SIGINT", () => shutdown(0));
process.on("SIGTERM", () => shutdown(0));
