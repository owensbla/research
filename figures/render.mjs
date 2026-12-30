import { once } from "node:events";
import { readFileSync } from "node:fs";
import { pathToFileURL } from "node:url";

const [build, measurements] = process.argv.slice(2);
const base = pathToFileURL(build + "/");
const { createProgramFromBytes } = await import(new URL("program.mjs", base));
const program = createProgramFromBytes(readFileSync(new URL("program.wasm", base)));
program.tables.Data.value.set(JSON.parse(measurements));

const pixels = program.tables.Frame.rgba;
for (let frame = -1; frame < 100; frame++) {
  program.exports.render(frame);
  const rgba = Buffer.from(new Uint8Array(pixels.buffer, pixels.byteOffset, pixels.byteLength));
  if (!process.stdout.write(rgba)) await once(process.stdout, "drain");
}
