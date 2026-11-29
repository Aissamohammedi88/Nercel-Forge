// Nercel Forge — extension VS Code
// Bridge entre VS Code et le CLI forge.py + presets partagés.
const vscode = require("vscode");
const { execFile } = require("child_process");
const fs = require("fs");
const os = require("os");
const path = require("path");

function cfg() { return vscode.workspace.getConfiguration("forge"); }
function forgeDir() {
  const d = cfg().get("forgeDir", "~/nercel-forge-1.0");
  const p = d.startsWith("~") ? path.join(os.homedir(), d.slice(1)) : d;
  return fs.existsSync(p) ? p : path.join(os.homedir(), "nercel-forge-1.0");
}
function presetsDir() {
  const p = path.join(os.homedir(), ".nercel-forge", "presets");
  fs.mkdirSync(p, { recursive: true });
  return p;
}
function run(cmd, args, cwd) {
  return new Promise((resolve) => {
    const t = vscode.window.createOutputChannel("Nercel Forge");
    t.show(true);
    t.appendLine("$ " + cmd + " " + args.join(" "));
    const child = execFile(cmd, args, { cwd, maxBuffer: 32 * 1024 * 1024 }, (err, stdout, stderr) => {
      if (stdout) t.appendLine(stdout);
      if (stderr) t.appendLine(stderr);
      resolve({ err, stdout, stderr });
    });
    child.on("error", (e) => { t.appendLine("erreur : " + e.message); resolve({ err: e }); });
  });
}
function py() { return cfg().get("pythonPath", "python3"); }

function activate(context) {
  const cmds = {
    "forge.train": async () => {
      const preset = await pickPreset();
      if (!preset) return;
      await run(py(), ["forge.py", "train", "--preset", preset], forgeDir());
    },
    "forge.generate": async () => {
      const prompt = await vscode.window.showInputBox({ prompt: "Prompt pour le modèle", value: "le robot" });
      if (prompt === undefined) return;
      const preset = await pickPreset();
      await run(py(), ["forge.py", "generate", "--preset", preset, "--prompt", prompt], forgeDir());
    },
    "forge.benchmark": async () => {
      await run(py(), ["forge.py", "benchmark"], forgeDir());
    },
    "forge.factory": async () => {
      await run(py(), ["forge.py", "factory"], forgeDir());
    },
    "forge.exportPreset": async () => {
      const name = await vscode.window.showInputBox({ prompt: "Nom du preset", value: "mon-preset" });
      if (!name) return;
      const json = JSON.stringify({ "_comment": "preset Nercel Forge — ouvre l'app desktop pour la liste complète des 308 options" }, null, 2);
      const file = path.join(presetsDir(), name + ".json");
      fs.writeFileSync(file, json);
      const doc = await vscode.workspace.openTextDocument(file);
      vscode.window.showTextDocument(doc);
      vscode.window.showInformationMessage("Preset créé : " + file + " (complète-le depuis l'app desktop)");
    },
    "forge.newPreset": async () => {
      await cmds["forge.exportPreset"]();
    },
    "forge.options": async () => {
      const r = await run(py(), ["forge.py", "options"], forgeDir());
    },
    "forge.openDesktop": async () => {
      await run(path.join(forgeDir(), "start_forge.sh"), [], forgeDir());
    }
  };
  for (const [id, fn] of Object.entries(cmds)) {
    context.subscriptions.push(vscode.commands.registerCommand(id, fn));
  }
  // watch des presets partagés : recharge la liste des presets
  if (vscode.workspace.createFileSystemWatcher) {
    const w = vscode.workspace.createFileSystemWatcher(path.join(presetsDir(), "*.json"));
    w.onDidChange(() => vscode.window.showInformationMessage("Nercel Forge : preset modifié — relance la commande pour voir les changements"));
    context.subscriptions.push(w);
  }
}

async function pickPreset() {
  const dir = presetsDir();
  let files = fs.readdirSync(dir).filter((f) => f.endsWith(".json")).slice(0, 50);
  if (!files.length) return undefined;
  const pick = await vscode.window.showQuickPick(files, { placeHolder: "Preset à utiliser" });
  return pick ? path.join(dir, pick) : undefined;
}

function deactivate() {}
module.exports = { activate, deactivate };
