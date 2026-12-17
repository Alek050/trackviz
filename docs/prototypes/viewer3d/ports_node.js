/* The page's ports of the package's layers (src/trackviz/viewer/ports) run outside the browser, so a
   check can set them against Python on the same frames: the files load into one context, as the page
   inlines them, and each call runs one port on one frame. JSON has no NaN, so both ways a NaN or an
   infinity travels as a string the other side turns back.

   stdin   {"files": [path, ...], "calls": [{"name": layer, "frame": {...}, "static": {...}}, ...]}
   stdout  [output or {"error": message}, ...], one per call, in order */
const fs = require("fs");
const vm = require("vm");

const SPECIAL = { __NaN__: NaN, __Inf__: Infinity, "__-Inf__": -Infinity };
const read = (text) => JSON.parse(text.replace(/-Infinity\b/g, '"__-Inf__"').replace(/\bInfinity\b/g, '"__Inf__"')
  .replace(/\bNaN\b/g, '"__NaN__"'), (_, v) => (typeof v === "string" && v in SPECIAL ? SPECIAL[v] : v));
const write = (value) => JSON.stringify(value, (_, v) => (typeof v !== "number" || Number.isFinite(v) ? v
  : Number.isNaN(v) ? "__NaN__" : v > 0 ? "__Inf__" : "__-Inf__"));

const job = read(fs.readFileSync(0, "utf8"));
const context = vm.createContext({ PORTS: {}, console });
for (const file of job.files) vm.runInContext(fs.readFileSync(file, "utf8"), context, { filename: file });
const out = job.calls.map(({ name, frame, static: given }) => {
  try {
    if (!(name in context.PORTS)) throw new Error(`no port named ${name}`);
    return context.PORTS[name](frame, given);
  } catch (err) {
    return { error: `${err.message}\n${err.stack}` };
  }
});
process.stdout.write(write(out));
