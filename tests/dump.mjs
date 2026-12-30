import fs from "node:fs";
import { parseUnit } from "../js/parser.js";
const dir = new URL("../content/", import.meta.url);
const units = fs.readdirSync(dir).filter(f => f.endsWith(".txt")).sort().map(f => parseUnit(fs.readFileSync(new URL(f, dir), "utf8")));
process.stdout.write(JSON.stringify(units));
