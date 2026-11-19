import { access, readdir } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { spawn } from "node:child_process";

const root = new URL("..", import.meta.url);
const staticJs = new URL("static/js/", root);

async function checkJavaScript(file) {
  await new Promise((resolve, reject) => {
    const child = spawn(process.execPath, ["--check", fileURLToPath(file)], { stdio: "inherit" });
    child.on("error", reject);
    child.on("exit", code => code === 0 ? resolve() : reject(new Error(`node --check failed for ${file}`)));
  });
}

await access(new URL("neon.ts", root));
const files = (await readdir(staticJs))
  .filter(file => file.endsWith(".js"))
  .map(file => new URL(file, staticJs));
await Promise.all(files.map(checkJavaScript));
console.log(`Build passed: checked ${files.length} browser JavaScript files and neon.ts.`);
