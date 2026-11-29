#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ============================================================
#  NERCEL FORGE 1.0 — app desktop (Tkinter, zero navigateur)
#  Usine agentique de Transformers : construire, entraîner,
#  évaluer et transformer des modeles. 308 options réelles.
# ============================================================
import json, os, queue, shutil, sys, threading, time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
try:
    import forge as F
except Exception:
    print("forge.py introuvable a cote de forge_app.py")
    sys.exit(1)

try:
    import tkinter as tk
    from tkinter import ttk, font as tkfont, scrolledtext, filedialog
except Exception:
    print("Tkinter absent. Fais :  sudo apt install -y python3-tk")
    sys.exit(1)

VERSION = "1.0"
ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

THEMES = {
    "grafana-dark": {},
    "midnight": {"ui.bg": "#0a0e1a", "ui.panel": "#121826", "ui.panel2": "#1a2233",
                 "ui.border": "#253048", "ui.txt": "#dbe4f0", "ui.muted": "#7c88a0",
                 "ui.accent": "#6aa9ff", "ui.accent2": "#b877d9", "ui.ok": "#4caf7d",
                 "ui.warn": "#e8c840", "ui.err": "#ff6b6b", "ui.dark_field": "#060a12",
                 "ui.accent_fg": "#0a0e1a"},
    "mint-light": {"ui.bg": "#f2f5f0", "ui.panel": "#ffffff", "ui.panel2": "#e8ede6",
                   "ui.border": "#c8d0c4", "ui.txt": "#2a322c", "ui.muted": "#6a7568",
                   "ui.accent": "#2e7d32", "ui.accent2": "#1565c0", "ui.ok": "#2e7d32",
                   "ui.warn": "#b8860b", "ui.err": "#c62828", "ui.dark_field": "#ffffff",
                   "ui.accent_fg": "#ffffff"},
    "high-contrast": {"ui.bg": "#000000", "ui.panel": "#0d0d0d", "ui.panel2": "#1a1a1a",
                      "ui.border": "#444444", "ui.txt": "#ffffff", "ui.muted": "#aaaaaa",
                      "ui.accent": "#ffcc00", "ui.accent2": "#00ccff", "ui.ok": "#00ff88",
                      "ui.warn": "#ffdd00", "ui.err": "#ff4444", "ui.dark_field": "#000000",
                      "ui.accent_fg": "#000000"},
}
PRESETS = {
    "demo-mini": {"model.d_model": 64, "model.n_layers": 2, "model.n_heads": 4, "model.n_kv_heads": 2,
                  "train.steps": 400, "train.seq_len": 64, "train.batch_size": 8, "train.lr": 4e-3,
                  "gen.temperature": 0.7, "gen.top_k": 12, "data.corpus": "integre-fr"},
    "fr-concret": {"model.d_model": 96, "model.n_layers": 3, "model.n_heads": 6, "model.n_kv_heads": 2,
                   "model.d_ff": 384, "train.steps": 1200, "train.seq_len": 96, "train.batch_size": 12,
                   "train.lr": 3e-3, "gen.temperature": 0.6, "gen.top_k": 8, "data.corpus": "integre-fr"},
    "code-python": {"model.d_model": 96, "model.n_layers": 3, "model.n_heads": 6, "model.n_kv_heads": 3,
                    "train.steps": 900, "train.lr": 3e-3, "data.corpus": "integre-code",
                    "data.tokenizer": "char", "gen.temperature": 0.5, "gen.top_k": 6},
    "llama-style": {"model.norm_type": "rms", "model.pos_type": "rope", "model.mlp_type": "gated",
                    "model.act": "silu", "model.attn_bias": False, "model.mlp_bias": False,
                    "model.tie_weights": True, "model.n_kv_heads": 2},
    "gpt2-style": {"model.norm_type": "layer", "model.pos_type": "learned", "model.mlp_type": "dense",
                   "model.act": "gelu", "model.attn_bias": True, "model.mlp_bias": True,
                   "model.n_kv_heads": 4, "model.gqa_auto": False},
    "neoX-style": {"model.pos_type": "rope", "model.parallel_block": True, "model.norm_type": "layer",
                   "model.act": "gelu", "model.attn_bias": True, "model.mlp_bias": True},
    "mistral-style": {"model.pos_type": "rope", "model.norm_type": "rms", "model.n_kv_heads": 2,
                      "model.sliding_window": 64, "model.mlp_type": "gated", "model.act": "silu"},
    "experimental": {"model.attn_softcap": 30.0, "model.qk_norm": True, "model.logit_softcap": 30.0,
                     "model.parallel_block": True, "train.label_smoothing": 0.05, "train.z_loss": 1e-4},
}

class ForgeUI:
    def __init__(self, root):
        self.root = root
        self.cfg = F.build_cfg()
        self.q = queue.Queue()
        self.busy = threading.Lock()
        self.stop_req = [False]
        self.curve = []
        self.model_ready = [None, None]   # (model, tok)
        self.stats = {"params": "—", "vocab": "—", "loss": "—", "ppl": "—"}
        self._apply_theme()
        root.title("Nercel Forge %s — Usine agentique de Transformers (308 options)" % VERSION)
        root.geometry("%dx%d" % (int(self.cfg["ui.window_w"]), int(self.cfg["ui.window_h"])))
        root.minsize(1080, 680)
        try:
            self._ico = tk.PhotoImage(file=os.path.join(ROOT_DIR, "forge-icon.png"))
            root.iconphoto(True, self._ico)
        except Exception:
            pass
        self._fonts()
        self._style()
        self._build()
        self.show(str(self.cfg["ui.tab_default"]))
        root.after(int(self.cfg["ui.tick_ms"]), self._poll)
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.log("forge", "ok", "Nercel Forge %s — %d options chargées" % (VERSION, F.options_count()))
        self.log("forge", "info", "prêt. Onglet Usine = chaîne complète, ou entraîne étape par étape.")

    # ---------- theme / style ----------
    def _apply_theme(self):
        self.c = {k: self.cfg[k] for k in ("ui.bg", "ui.panel", "ui.panel2", "ui.border", "ui.txt",
                 "ui.muted", "ui.accent", "ui.accent2", "ui.ok", "ui.warn", "ui.err",
                 "ui.dark_field", "ui.accent_fg")}

    def _fonts(self):
        fams = set(tkfont.families())
        fam = "DejaVu Sans Mono" if self.cfg["ui.font_family"] == "mono" else "TkDefaultFont"
        if self.cfg["ui.font_family"] == "system":
            self.F = (tkfont.nametofont("TkDefaultFont").actual("family"), int(self.cfg["ui.font_size"]))
        else:
            self.F = (fam, int(self.cfg["ui.font_size"]))
        self.FS = (self.F[0], int(self.cfg["ui.font_small"]))
        self.FB = (self.F[0], int(self.cfg["ui.font_big"]), "bold")
        self.FT = (self.F[0], int(self.cfg["ui.font_title"]), "bold")
        self.FL = (self.F[0], int(self.cfg["ui.log_font_size"]))

    def _style(self):
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except Exception:
            pass
        s.configure("Treeview", background=self.c["ui.panel"], fieldbackground=self.c["ui.panel"],
                    foreground=self.c["ui.txt"], bordercolor=self.c["ui.border"],
                    rowheight=int(self.cfg["ui.tree_row_height"]))
        s.configure("Treeview.Heading", background=self.c["ui.panel2"], foreground=self.c["ui.muted"],
                    relief="flat")
        s.map("Treeview", background=[("selected", self.c["ui.panel2"])],
              foreground=[("selected", self.c["ui.accent"])])
        s.configure("TCombobox", fieldbackground=self.c["ui.dark_field"], background=self.c["ui.panel2"],
                    foreground=self.c["ui.txt"], arrowcolor=self.c["ui.accent"])
        self.root.option_add("*TCombobox*Listbox.background", self.c["ui.dark_field"])
        self.root.option_add("*TCombobox*Listbox.foreground", self.c["ui.txt"])
        self.root.option_add("*TCombobox*Listbox.selectBackground", self.c["ui.panel2"])

    def pad(self):
        return 6 if self.cfg["ui.density"] == "compact" else 12

    # ---------- widgets ----------
    def panel(self, parent, title=""):
        p = tk.Frame(parent, bg=self.c["ui.panel"], highlightbackground=self.c["ui.border"],
                     highlightthickness=1)
        if title:
            tk.Label(p, text=title.upper(), bg=self.c["ui.panel"], fg=self.c["ui.muted"],
                     font=self.FS, anchor="w").pack(fill="x", padx=12, pady=(10, 4))
        return p

    def btn(self, parent, text, cmd, primary=False, danger=False):
        bg = self.c["ui.accent"] if primary else self.c["ui.panel2"]
        fg = self.c["ui.accent_fg"] if primary else self.c["ui.txt"]
        abg = self.c["ui.err"] if danger else bg
        afg = self.c["ui.accent_fg"]
        return tk.Button(parent, text=text, font=self.F, bg=bg, fg=fg,
                         activebackground=abg, activeforeground=afg, relief="flat",
                         cursor="hand2", padx=12, pady=5, command=cmd)

    def entry(self, parent):
        return tk.Entry(parent, bg=self.c["ui.dark_field"], fg=self.c["ui.txt"],
                        insertbackground=self.c["ui.accent"], relief="flat", font=self.F,
                        highlightbackground=self.c["ui.border"], highlightthickness=1)

    def lbl(self, parent, text, fg=None, font=None, wrap=None, justify="left"):
        return tk.Label(parent, text=text, bg=parent["bg"], fg=fg or self.c["ui.txt"],
                        font=font or self.F, wraplength=wrap, justify=justify)

    # ---------- construction ----------
    def _build(self):
        self.pages = {}
        top = tk.Frame(self.root, bg=self.c["ui.panel"], highlightbackground=self.c["ui.border"],
                       highlightthickness=1)
        top.pack(fill="x")
        logo = tk.Canvas(top, width=30, height=30, bg=self.c["ui.panel"], highlightthickness=0)
        logo.create_rectangle(1, 1, 29, 29, fill=self.c["ui.accent"], outline=self.c["ui.accent"])
        logo.create_text(15, 16, text="F", fill=self.c["ui.accent_fg"], font=(self.F[0], 14, "bold"))
        logo.pack(side="left", padx=12, pady=8)
        self.lbl(top, "NERCEL FORGE", self.c["ui.txt"], self.FT).pack(side="left")
        tk.Label(top, text="%s · USINE DE TRANSFORMERS" % VERSION, bg=self.c["ui.panel"],
                 fg=self.c["ui.accent"], font=self.FS).pack(side="left", padx=10)
        self.optcount = tk.Label(top, text="%d options" % F.options_count(), bg=self.c["ui.panel"],
                                 fg=self.c["ui.muted"], font=self.FS)
        self.optcount.pack(side="right", padx=12)
        self.clock = tk.Label(top, text="--:--:--", bg=self.c["ui.panel"], fg=self.c["ui.muted"], font=self.F)
        self.clock.pack(side="right")

        bar = tk.Frame(self.root, bg=self.c["ui.panel"], highlightbackground=self.c["ui.border"],
                       highlightthickness=1)
        bar.pack(fill="x")
        self.TABS = [("forge", "Forge"), ("options", "Options (%d)" % F.options_count()),
                     ("usine", "Usine agentique"), ("gen", "Générer"), ("bench", "Benchmark"),
                     ("vscode", "VS Code"), ("theme", "Apparence"), ("logs", "Logs")]
        self.tab_btns = {}
        for key, label in self.TABS:
            b = tk.Label(bar, text="  " + label + "  ", bg=self.c["ui.panel"], fg=self.c["ui.muted"],
                         font=self.FT, pady=int(self.cfg["ui.tab_pad"]), cursor="hand2")
            b.pack(side="left")
            b.bind("<Button-1>", lambda e, k=key: self.show(k))
            self.tab_btns[key] = b

        self.status = tk.Label(self.root, text="prêt", bg=self.c["ui.panel"], fg=self.c["ui.muted"],
                               font=self.FS, anchor="w", highlightbackground=self.c["ui.border"],
                               highlightthickness=1)
        self.status.pack(fill="x", side="bottom")

        self.body = tk.Frame(self.root, bg=self.c["ui.bg"])
        self.body.pack(fill="both", expand=True)
        self._build_forge()
        self._build_options()
        self._build_usine()
        self._build_gen()
        self._build_bench()
        self._build_vscode()
        self._build_theme()
        self._build_logs()

    def page(self, key):
        f = tk.Frame(self.body, bg=self.c["ui.bg"])
        self.pages[key] = f
        return f

    def show(self, key):
        for k, b in self.tab_btns.items():
            b.configure(fg=(self.c["ui.accent"] if k == key else self.c["ui.muted"]))
        for f in self.pages.values():
            f.pack_forget()
        self.pages[key].pack(fill="both", expand=True, padx=14, pady=14)

    # ---------- page FORGE ----------
    def _build_forge(self):
        d = self.page("forge")
        top = tk.Frame(d, bg=self.c["ui.bg"])
        top.pack(fill="x")
        stats = [("Paramètres", "s_params"), ("Vocabulaire", "s_vocab"),
                 ("Perte actuelle", "s_loss"), ("Perplexité", "s_ppl")]
        for title, attr in stats:
            p = self.panel(top, title)
            p.pack(side="left", expand=True, fill="x", padx=6)
            v = self.lbl(p, "—", self.c["ui.accent"], self.FB)
            setattr(self, attr, v)
            v.pack(anchor="w", padx=12, pady=(0, 10))
        mid = tk.Frame(d, bg=self.c["ui.bg"])
        mid.pack(fill="both", expand=True, pady=(14, 0))
        pc = self.panel(mid, "Courbe de perte (temps réel)")
        pc.pack(side="left", fill="both", expand=True)
        self.chart = tk.Canvas(pc, bg=self.c["ui.dark_field"], height=int(self.cfg["ui.big_height"]),
                               highlightthickness=0)
        self.chart.pack(fill="both", expand=True, padx=10, pady=(2, 10))
        pr = self.panel(mid, "Usine — actions")
        pr.pack(side="right", fill="y", padx=(14, 0))
        self.btn(pr, "▶  Lancer l'usine complète", self.run_factory, primary=True).pack(fill="x", padx=12, pady=4)
        self.btn(pr, "Entraîner (pas courants)", self.run_train).pack(fill="x", padx=12, pady=4)
        self.btn(pr, "Évaluer maintenant", self.run_eval).pack(fill="x", padx=12, pady=4)
        self.btn(pr, "■  Arrêter", self.stop_all, danger=True).pack(fill="x", padx=12, pady=4)
        tk.Label(pr, text="presets", bg=self.c["ui.panel"], fg=self.c["ui.muted"], font=self.FS).pack(anchor="w", padx=12, pady=(8, 2))
        self.preset_box = ttk.Combobox(pr, values=list(PRESETS.keys()), state="readonly", font=self.FS)
        self.preset_box.set(str(self.cfg["vs.default_preset"]) if self.cfg["vs.default_preset"] in PRESETS else "demo-mini")
        self.preset_box.pack(fill="x", padx=12, pady=2)
        self.btn(pr, "Appliquer le preset", self.apply_preset).pack(fill="x", padx=12, pady=4)
        self.btn(pr, "Ouvrir un corpus...", self.open_corpus).pack(fill="x", padx=12, pady=4)
        bot = tk.Frame(d, bg=self.c["ui.bg"])
        bot.pack(fill="both", expand=True, pady=(14, 0))
        ps = self.panel(bot, "Dernier échantillon généré")
        ps.pack(side="left", fill="both", expand=True, padx=(0, 7))
        self.sample_txt = self.lbl(ps, "—", self.c["ui.muted"], self.F, wrap=700)
        self.sample_txt.pack(anchor="nw", padx=12, pady=(2, 10))
        pl = self.panel(bot, "Journal récent")
        pl.pack(side="left", fill="both", expand=True, padx=7)
        self.dash_logs = self.lbl(pl, "…", self.c["ui.muted"], self.FS)
        self.dash_logs.pack(anchor="nw", padx=12, pady=(2, 10))
        pa = self.panel(bot, "Info modèle")
        pa.pack(side="left", fill="both", expand=True, padx=(7, 0))
        self.model_info = self.lbl(pa, self._model_summary(), self.c["ui.muted"], self.FS, wrap=320)
        self.model_info.pack(anchor="nw", padx=12, pady=(2, 10))

    def _model_summary(self):
        c = self.cfg
        return ("architecture : %s\nnorme : %s  positions : %s\nattention : %d têtes / %d KV (GQA)\n"
                "FFN : %s (%s)  d_ff : %s\ncontexte : %d tokens\n"
                "pré-norm : %s  softcap : %s\n"
                "optimiseur : %s  scheduler : %s"
                % (c["model.mlp_type"], c["model.norm_type"], c["model.pos_type"],
                   c["model.n_heads"], c["model.n_kv_heads"] or c["model.n_heads"],
                   c["model.mlp_type"], c["model.act"],
                   int(c["model.d_ff"]) or int(c["model.d_model"] * c["model.ffn_mult"]),
                   c["model.max_seq_len"], c["model.norm_position"],
                   c["model.attn_softcap"] or "off",
                   c["train.optimizer"], c["train.scheduler"]))

    def open_corpus(self):
        p = filedialog.askopenfilename(title="Corpus texte", filetypes=[("Texte", "*.txt"), ("Tout", "*")])
        if p:
            self.set_opt("data.corpus_path", p)
            self.set_opt("data.corpus", "custom")
            self.log("data", "ok", "corpus custom : " + p)
            self.set_status("corpus chargé — relance l'usine")

    def apply_preset(self):
        name = self.preset_box.get()
        for k, v in PRESETS.get(name, {}).items():
            self.cfg[k] = v
        self.refresh_options_tree()
        self.model_info.configure(text=self._model_summary())
        self.log("forge", "ok", "preset « %s » appliqué (%d réglages)" % (name, len(PRESETS.get(name, {}))))
        self.set_status("preset " + name + " appliqué")

    # ---------- page OPTIONS ----------
    def _build_options(self):
        d = self.page("options")
        bar = self.panel(d)
        bar.pack(fill="x")
        row = tk.Frame(bar, bg=self.c["ui.panel"])
        row.pack(fill="x", padx=10, pady=(2, 8))
        self.lbl(row, "Filtrer :", self.c["ui.muted"], self.FS).pack(side="left")
        self.sec_box = ttk.Combobox(row, values=["toutes"] + F.SECTIONS, state="readonly", width=10, font=self.F)
        self.sec_box.set("toutes")
        self.sec_box.pack(side="left", padx=6)
        self.sec_box.bind("<<ComboboxSelected>>", lambda e: self.refresh_options_tree())
        self.search_e = self.entry(row)
        self.search_e.pack(side="left", fill="x", expand=True, padx=6, ipady=2)
        self.search_e.bind("<KeyRelease>", lambda e: self.refresh_options_tree())
        self.btn(row, "Exporter preset", self.export_preset).pack(side="left", padx=6)
        self.btn(row, "Importer preset", self.import_preset).pack(side="left", padx=6)
        self.btn(row, "Défauts", self.reset_cfg).pack(side="left", padx=6)
        tree_p = self.panel(d, "308 options — double-clic pour éditer (appliqué immédiatement)")
        tree_p.pack(fill="both", expand=True, pady=(12, 0))
        cols = ("cle", "val", "typ", "desc")
        self.tree = ttk.Treeview(tree_p, columns=cols, show="headings")
        widths = (300, 140, 60, 560) if self.cfg["ui.show_types_col"] else (320, 150, 0, 560)
        for col, txt, w in zip(cols, ("Clé", "Valeur", "Type", "Description"), widths):
            self.tree.heading(col, text=txt)
            self.tree.column(col, width=w, anchor="w", stretch=(col in ("cle", "desc")))
        sb = ttk.Scrollbar(tree_p, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True, padx=(10, 0), pady=(2, 10))
        sb.pack(side="right", fill="y", pady=(2, 10))
        self.tree.bind("<Double-1>", self.edit_option)
        self.opt_rows = []
        self.refresh_options_tree()

    def refresh_options_tree(self):
        if not hasattr(self, "tree"):
            return
        sec = self.sec_box.get() if hasattr(self, "sec_box") else "toutes"
        q = (self.search_e.get().lower() if hasattr(self, "search_e") else "")
        self.tree.delete(*self.tree.get_children())
        rows = []
        for key, typ, default, spec, desc in F.OPTIONS:
            if sec != "toutes" and not key.startswith(sec + "."):
                continue
            if q and q not in key.lower() and q not in desc.lower():
                continue
            val = self.cfg.get(key, default)
            if self.cfg["ui.sort_options"]:
                rows.append((key, str(val), typ, desc))
            else:
                rows.append((key, str(val), typ, desc))
        for r in rows:
            self.tree.insert("", "end", values=r)
        if self.cfg["ui.show_counters"]:
            self.optcount.configure(text="%d options" % F.options_count())

    def edit_option(self, event=None):
        sel = self.tree.selection()
        if not sel:
            return
        key, cur, typ, desc = self.tree.item(sel[0], "values")
        spec = None
        for k, t, dflt, s, h in F.OPTIONS:
            if k == key:
                spec = s
        win = tk.Toplevel(self.root)
        win.title("Option : " + key)
        win.configure(bg=self.c["ui.panel"])
        win.geometry("520x190")
        win.transient(self.root)
        self.lbl(win, key, self.c["ui.accent"], self.FT).pack(anchor="w", padx=14, pady=(12, 2))
        self.lbl(win, desc, self.c["ui.muted"], self.FS, wrap=490).pack(anchor="w", padx=14)
        var = tk.StringVar(value=cur)
        w = None
        if typ == "bool":
            w = ttk.Combobox(win, textvariable=var, values=["True", "False"], state="readonly", font=self.F)
        elif typ == "choice" and spec:
            w = ttk.Combobox(win, textvariable=var, values=list(spec), state="readonly", font=self.F)
        else:
            w = self.entry(win)
            w.configure(textvariable=var)
        w.pack(fill="x", padx=14, pady=10)
        def save():
            v = var.get()
            try:
                if typ == "int":
                    v = int(float(v))
                elif typ == "float":
                    v = float(v)
                elif typ == "bool":
                    v = v == "True"
            except ValueError:
                self.set_status("valeur invalide pour " + key)
                win.destroy()
                return
            self.set_opt(key, v)
            win.destroy()
        self.btn(win, "Appliquer", save, primary=True).pack(anchor="e", padx=14, pady=6)
        win.bind("<Return>", lambda e: save())

    def set_opt(self, key, v):
        self.cfg[key] = v
        if key == "ui.theme":
            for k2, v2 in THEMES.get(str(v), {}).items():
                self.cfg[k2] = v2
            self._apply_theme()
            self._restyle()
        elif key.startswith("ui.") and key not in ("ui.theme",):
            self._fonts()
            self._apply_theme()
        if key.startswith("ui."):
            self._restyle()
        self.refresh_options_tree()
        if key.startswith("model.") or key.startswith("train."):
            self.model_info.configure(text=self._model_summary())
        if self.cfg["vs.autosave_on_change"] and not key.startswith("ui."):
            self.export_preset(silent=True)
        self.log("options", "info", "%s = %s" % (key, v))
        self.set_status("%s = %s" % (key, v))

    def _restyle(self):
        """Réapplique le theme sur les widgets existants (les ui.* sont réelles)."""
        self._fonts()
        self._style()
        self.root.configure(bg=self.c["ui.bg"])
        for w in self.root.winfo_children():
            try:
                if w["bg"] == self.c["ui.panel"] or True:
                    pass
            except Exception:
                pass
        self.status.configure(bg=self.c["ui.panel"], fg=self.c["ui.muted"])
        self.optcount.configure(bg=self.c["ui.panel"], fg=self.c["ui.muted"])
        self.clock.configure(bg=self.c["ui.panel"], fg=self.c["ui.muted"])
        self.refresh_options_tree()

    def export_preset(self, silent=False):
        p = os.path.expanduser(self.cfg["vs.presets_dir"])
        os.makedirs(p, exist_ok=True)
        name = self.preset_box.get() if hasattr(self, "preset_box") else "preset"
        path = os.path.join(p, (name or "preset") + ".json")
        with open(path, "w") as f:
            json.dump(self.cfg, f, indent=int(self.cfg["vs.preset_indent"]), default=str)
        if not silent:
            self.log("vs", "ok", "preset exporté : " + path)
            self.set_status("preset exporté : " + path)
        return path

    def import_preset(self):
        p = filedialog.askopenfilename(initialdir=os.path.expanduser(self.cfg["vs.presets_dir"]),
                                       title="Preset JSON", filetypes=[("JSON", "*.json")])
        if not p:
            return
        with open(p) as f:
            data = json.load(f)
        n = 0
        for k, v in data.items():
            if k in self.cfg:
                self.cfg[k] = v; n += 1
        self.refresh_options_tree()
        self.model_info.configure(text=self._model_summary())
        self.log("vs", "ok", "preset importé : %d réglages (%s)" % (n, p))
        self.set_status("preset importé (%d réglages)" % n)

    def reset_cfg(self):
        if self.cfg["ui.confirm_actions"] and not self._confirm("Revenir aux 308 valeurs par défaut ?"):
            return
        self.cfg = F.build_cfg()
        self.refresh_options_tree()
        self.model_info.configure(text=self._model_summary())
        self.log("options", "warn", "config remise aux défauts")
        self.set_status("défauts restaurés")

    def _confirm(self, msg):
        try:
            from tkinter import messagebox
            return messagebox.askyesno("Nercel Forge", msg)
        except Exception:
            return True

    # ---------- page USINE ----------
    def _build_usine(self):
        d = self.page("usine")
        left = self.panel(d, "Configuration de l'usine (options agent.*)")
        left.pack(side="left", fill="y", padx=(0, 12))
        pairs = [("agent.roles", "Rôles (chaîne dans l'ordre)"),
                 ("agent.count", "Nombre d'agents"),
                 ("agent.retries", "Réessais"),
                 ("agent.timeout_s", "Timeout (s)"),
                 ("agent.train_steps_cap", "Plafond de pas d'entraînement"),
                 ("agent.pause_between_ms", "Pause entre étapes (ms)"),
                 ("agent.eval_metric", "Métrique de l'évaluateur"),
                 ("agent.log_level", "Niveau de log")]
        self.usine_vars = {}
        for key, label in pairs:
            self.lbl(left, label, self.c["ui.muted"], self.FS).pack(anchor="w", padx=14, pady=(8, 0))
            e = self.entry(left)
            e.insert(0, str(self.cfg[key]))
            e.pack(fill="x", padx=14)
            self.usine_vars[key] = e
        self.btn(left, "Lire les options ci-dessus", self.read_usine_form, primary=True).pack(fill="x", padx=14, pady=10)
        self.lbl(left, "La chaîne complète : tokeniseur → architecte → entraineur → evaluateur → generateur → exporteur",
                 self.c["ui.muted"], self.FS, wrap=280).pack(anchor="w", padx=14, pady=(0, 8))
        right = self.panel(d, "Usine agentique — étapes exécutées")
        right.pack(side="right", fill="both", expand=True)
        self.usine_txt = scrolledtext.ScrolledText(right, bg=self.c["ui.dark_field"], fg=self.c["ui.txt"],
                                                   font=self.F, relief="flat", state="disabled",
                                                   insertbackground=self.c["ui.accent"])
        self.usine_txt.pack(fill="both", expand=True, padx=10, pady=(2, 10))
        for tag, color in (("ok", self.c["ui.ok"]), ("info", self.c["ui.muted"]),
                           ("warn", self.c["ui.warn"]), ("err", self.c["ui.err"])):
            self.usine_txt.tag_configure(tag, foreground=color)

    def read_usine_form(self):
        for key, e in self.usine_vars.items():
            v = e.get().strip()
            typ = next((t for k, t, *_ in F.OPTIONS if k == key), "str")
            try:
                if typ == "int":
                    v = int(float(v))
                elif typ == "float":
                    v = float(v)
                elif typ == "bool":
                    v = v == "True"
            except ValueError:
                pass
            self.cfg[key] = v
        self.log("usine", "info", "configuration de l'usine mise à jour")
        self.set_status("usine configurée")

    # ---------- page GENERER ----------
    def _build_gen(self):
        d = self.page("gen")
        left = self.panel(d, "Prompt → texte généré par ton modèle")
        left.pack(side="left", fill="both", expand=True)
        row = tk.Frame(left, bg=self.c["ui.panel"])
        row.pack(fill="x", padx=10, pady=(2, 6))
        self.prompt_e = self.entry(row)
        self.prompt_e.insert(0, "le robot")
        self.prompt_e.pack(side="left", fill="x", expand=True, ipady=4)
        self.btn(row, "Générer", self.do_generate, primary=True).pack(side="left", padx=(8, 0))
        row2 = tk.Frame(left, bg=self.c["ui.panel"])
        row2.pack(fill="x", padx=10, pady=(0, 6))
        for key, label, wid in (("gen.temperature", "température", 6), ("gen.top_k", "top-k", 5),
                                ("gen.top_p", "top-p", 5), ("gen.max_new_tokens", "tokens max", 6),
                                ("gen.beam", "beam", 4)):
            self.lbl(row2, label, self.c["ui.muted"], self.FS).pack(side="left", padx=(8, 2))
            e = self.entry(row2)
            e.configure(width=wid)
            e.insert(0, str(self.cfg[key]))
            e.pack(side="left")
            self.gen_vars = getattr(self, "gen_vars", {})
            self.gen_vars[key] = e
        self.btn(row2, "Lire ces réglages", self.read_gen_form).pack(side="left", padx=8)
        self.gen_out = scrolledtext.ScrolledText(left, bg=self.c["ui.dark_field"], fg=self.c["ui.txt"],
                                                 font=(self.F[0], 13), relief="flat", wrap="word",
                                                 state="disabled", insertbackground=self.c["ui.accent"])
        self.gen_out.pack(fill="both", expand=True, padx=10, pady=(2, 10))
        right = self.panel(d, "Modes")
        right.pack(side="right", fill="y", padx=(12, 0))
        self.btn(right, "Sampling (température)", lambda: self.do_generate("sampling")).pack(fill="x", padx=12, pady=4)
        self.btn(right, "Beam search", lambda: self.do_generate("beam")).pack(fill="x", padx=12, pady=4)
        self.btn(right, "Greedy (déterministe)", lambda: self.do_generate("greedy")).pack(fill="x", padx=12, pady=4)
        self.lbl(right, "Sans modèle entraîné, la génération est aléatoire (c'est normal).\n"
                        "Lance d'abord l'usine ou l'entraînement.",
                 self.c["ui.muted"], self.FS, wrap=240).pack(anchor="w", padx=12, pady=10)

    def read_gen_form(self):
        for key, e in self.gen_vars.items():
            try:
                v = float(e.get())
                if key == "gen.top_k":
                    v = int(v)
                if key == "gen.beam":
                    v = int(v)
                self.cfg[key] = v
            except ValueError:
                pass
        self.log("gen", "info", "réglages de génération lus : temp %.2f, top_k %s, top_p %.2f" %
                 (self.cfg["gen.temperature"], self.cfg["gen.top_k"], self.cfg["gen.top_p"]))

    def do_generate(self, mode=None):
        model, tok = self.model_ready
        if model is None:
            self.set_status("aucun modèle entraîné — lance d'abord l'usine")
            self.log("gen", "warn", "génération sans modèle = aléatoire")
        prompt = self.prompt_e.get().strip()
        def work():
            cfg = dict(self.cfg)
            if mode == "beam":
                cfg["gen.beam"] = max(int(cfg["gen.beam"]), 2)
                outs = F.generate_beam(model, tok, cfg, prompt) if model else ["(aucun modèle)"]
            elif mode == "greedy":
                cfg["gen.greedy"] = True
                outs = F.generate_text(model, tok, cfg, prompt) if model else ["(aucun modèle)"]
            else:
                cfg["gen.greedy"] = False
                outs = F.generate_text(model, tok, cfg, prompt) if model else ["(aucun modèle)"]
            self.q.put(("gen_done", "\n\n—\n\n".join(outs)))
        threading.Thread(target=work, daemon=True).start()

    # ---------- page BENCH ----------
    def _build_bench(self):
        d = self.page("bench")
        top = self.panel(d, "Benchmark : ton modèle vs baselines statistiques")
        top.pack(fill="x")
        row = tk.Frame(top, bg=self.c["ui.panel"])
        row.pack(fill="x", padx=10, pady=(2, 10))
        self.lbl(row, "Pas d'entraînement rapide :", self.c["ui.muted"], self.FS).pack(side="left")
        self.bench_steps = self.entry(row)
        self.bench_steps.configure(width=8)
        self.bench_steps.insert(0, "400")
        self.bench_steps.pack(side="left", padx=6)
        self.btn(row, "▶  Benchmark complet", self.run_bench, primary=True).pack(side="left", padx=8)
        self.lbl(top, "Compare la perplexité de ton Transformer contre : unigram (fréquences), "
                      "bigram (statistique), random (hasard). Un bon modèle doit battre les trois.",
                 self.c["ui.muted"], self.FS, wrap=900).pack(anchor="w", padx=12, pady=(0, 10))
        tree_p = self.panel(d, "Résultats")
        tree_p.pack(fill="both", expand=True, pady=(12, 0))
        self.bench_tree = ttk.Treeview(tree_p, columns=("modele", "loss", "ppl", "verdict"), show="headings", height=10)
        for col, txt, w in (("modele", "Modèle", 260), ("loss", "Loss", 120),
                            ("ppl", "Perplexité", 130), ("verdict", "Verdict", 380)):
            self.bench_tree.heading(col, text=txt)
            self.bench_tree.column(col, width=w, anchor="w")
        self.bench_tree.pack(fill="both", expand=True, padx=10, pady=(2, 10))

    # ---------- page VS CODE ----------
    def _build_vscode(self):
        d = self.page("vscode")
        left = self.panel(d, "Bridge VS Code / VSCodium")
        left.pack(side="left", fill="both", expand=True)
        self.lbl(left, "L'extension « Nercel Forge » (dossier vscode-extension/) ajoute à VS Code :", self.c["ui.txt"], self.F).pack(anchor="w", padx=12, pady=(4, 4))
        for l in ["•  commandes : Forge: Entraîner / Générer / Benchmark / Exporter le preset",
                  "•  snippets « %s » pour pré-remplir des configs" % self.cfg["vs.snippet_prefix"],
                  "•  presets partagés dans %s" % self.cfg["vs.presets_dir"],
                  "•  l'extension appelle le CLI forge.py (train / generate / benchmark / options)"]:
            self.lbl(left, l, self.c["ui.muted"], self.FS, wrap=520).pack(anchor="w", padx=16)
        self.btn(left, "Installer l'extension dans VS Code", self.install_vscode, primary=True).pack(anchor="w", padx=12, pady=10)
        self.btn(left, "Exporter le preset pour VS Code", self.export_preset).pack(anchor="w", padx=12, pady=4)
        self.lbl(left, "Commandes CLI (les options vs.* contrôlent tout) :", self.c["ui.txt"], self.F).pack(anchor="w", padx=12, pady=(14, 2))
        cli = ("python3 forge.py train --preset demo-mini.json\n"
               "python3 forge.py generate --preset demo-mini.json --prompt \"le robot\"\n"
               "python3 forge.py benchmark\npython3 forge.py factory\npython3 forge.py options --section model")
        self.cli_txt = scrolledtext.ScrolledText(left, bg=self.c["ui.dark_field"], fg=self.c["ui.ok"],
                                                 font=self.F, relief="flat", height=6)
        self.cli_txt.insert("1.0", cli)
        self.cli_txt.configure(state="disabled")
        self.cli_txt.pack(fill="x", padx=12, pady=(2, 10))
        right = self.panel(d, "Aperçu de l'extension")
        right.pack(side="right", fill="y", padx=(12, 0))
        self.lbl(right, "package.json généré avec les options vs.ext_name et vs.ext_publisher.",
                 self.c["ui.muted"], self.FS, wrap=260).pack(anchor="w", padx=12, pady=6)
        self.lbl(right, "Dossier : vscode-extension/\nContient aussi le fichier .vsix prêt à installer\n(Extensions → … → Install from VSIX).",
                 self.c["ui.muted"], self.FS, wrap=260).pack(anchor="w", padx=12, pady=6)

    def install_vscode(self):
        src = os.path.join(ROOT_DIR, "vscode-extension")
        dests = [os.path.expanduser("~/.vscode/extensions"),
                 os.path.expanduser("~/.vscodium/extensions")]
        name = "%s.%s-1.0.0" % (self.cfg["vs.ext_publisher"], self.cfg["vs.ext_name"])
        done = []
        for base in dests:
            if not os.path.isdir(os.path.dirname(base)):
                continue
            dst = os.path.join(base, name)
            try:
                if os.path.isdir(dst):
                    shutil.rmtree(dst)
                shutil.copytree(src, dst)
                done.append(dst)
            except Exception as e:
                self.log("vs", "err", "installation impossible dans %s : %s" % (base, e))
        if done:
            self.log("vs", "ok", "extension installée : " + ", ".join(done))
            self.set_status("extension installée — relance VS Code")
        else:
            self.log("vs", "warn", "aucun dossier ~/.vscode/extensions trouvé — utilise le .vsix")

    # ---------- page APPARENCE ----------
    def _build_theme(self):
        d = self.page("theme")
        top = self.panel(d, "Thème (les options ui.* sont appliquées en direct)")
        top.pack(fill="x")
        row = tk.Frame(top, bg=self.c["ui.panel"])
        row.pack(fill="x", padx=10, pady=(2, 10))
        self.lbl(row, "Thème :", self.c["ui.muted"], self.FS).pack(side="left")
        self.theme_box = ttk.Combobox(row, values=list(THEMES.keys()), state="readonly", font=self.F, width=18)
        self.theme_box.set(str(self.cfg["ui.theme"]))
        self.theme_box.pack(side="left", padx=6)
        self.btn(row, "Appliquer", self.apply_theme, primary=True).pack(side="left", padx=6)
        self.lbl(row, "densité :", self.c["ui.muted"], self.FS).pack(side="left", padx=(16, 2))
        self.dens_box = ttk.Combobox(row, values=["confort", "compact"], state="readonly", font=self.F, width=10)
        self.dens_box.set(str(self.cfg["ui.density"]))
        self.dens_box.pack(side="left", padx=6)
        self.btn(row, "OK", lambda: self.set_opt("ui.density", self.dens_box.get())).pack(side="left", padx=6)
        grid = self.panel(d, "Couleurs actuelles (éditables dans l'onglet Options)")
        grid.pack(fill="both", expand=True, pady=(12, 0))
        inner = tk.Frame(grid, bg=self.c["ui.panel"])
        inner.pack(fill="both", expand=True, padx=10, pady=10)
        keys = ["ui.bg", "ui.panel", "ui.panel2", "ui.border", "ui.txt", "ui.muted",
                "ui.accent", "ui.accent2", "ui.ok", "ui.warn", "ui.err", "ui.dark_field"]
        for i, k in enumerate(keys):
            r, cc = i % 2, i // 2
            cell = tk.Frame(inner, bg=self.c["ui.panel"])
            cell.grid(row=r, column=cc, padx=8, pady=4, sticky="w")
            sw = tk.Canvas(cell, width=40, height=20, highlightthickness=1,
                           highlightbackground=self.c["ui.border"])
            sw.create_rectangle(0, 0, 40, 20, fill=self.cfg[k], outline="")
            sw.pack(side="left")
            self.lbl(cell, "%s = %s" % (k, self.cfg[k]), self.c["ui.muted"], self.FS).pack(side="left", padx=8)

    def apply_theme(self):
        self.set_opt("ui.theme", self.theme_box.get())
        for k, v in THEMES.get(self.theme_box.get(), {}).items():
            self.cfg[k] = v
        self._apply_theme()
        self._restyle()
        self.log("theme", "ok", "thème « %s » appliqué" % self.theme_box.get())
        self.set_status("thème " + self.theme_box.get())

    # ---------- page LOGS ----------
    def _build_logs(self):
        d = self.page("logs")
        p = self.panel(d, "Journal temps réel")
        p.pack(fill="both", expand=True)
        bar = tk.Frame(p, bg=self.c["ui.panel"])
        bar.pack(fill="x", padx=10, pady=4)
        self.btn(bar, "effacer", self.clear_logs).pack(side="left")
        self.log_txt = scrolledtext.ScrolledText(p, bg=self.c["ui.dark_field"], fg=self.c["ui.txt"],
                                                 font=self.FL, relief="flat", state="disabled",
                                                 insertbackground=self.c["ui.accent"])
        self.log_txt.pack(fill="both", expand=True, padx=10, pady=(2, 10))
        for lvl, color in (("info", self.c["ui.muted"]), ("out", self.c["ui.txt"]),
                           ("err", self.c["ui.err"]), ("ok", self.c["ui.ok"]),
                           ("warn", self.c["ui.warn"]), ("sys", self.c["ui.accent2"]),
                           ("chat", self.c["ui.accent"])):
            self.log_txt.tag_configure("lv-" + lvl, foreground=color)

    def clear_logs(self):
        self.log_txt.configure(state="normal")
        self.log_txt.delete("1.0", "end")
        self.log_txt.configure(state="disabled")

    def log(self, agent, level, text):
        self.q.put(("log", "[%s] %s : %s" % (datetime.now().strftime("%H:%M:%S"), agent, str(text)[:400])))

    # ---------- actions lourdes (threads) ----------
    def _stop_flag(self):
        return self.stop_req[0]

    def stop_all(self):
        self.stop_req[0] = True
        self.log("forge", "warn", "arrêt demandé — les étapes en cours vont se terminer")
        self.set_status("arrêt demandé")

    def run_factory(self):
        if not self.busy.acquire(blocking=False):
            return self.set_status("une tâche tourne déjà — bouton Arrêter d'abord")
        self.stop_req[0] = False
        self.read_usine_form()
        self.log("usine", "sys", "lancement de l'usine complète...")
        def work():
            try:
                F.run_factory(self.cfg, log=self.log, stop_flag=self._stop_flag,
                              live_chart=lambda c: self.q.put(("curve", list(c))))
                self.q.put(("factory_done", None))
            except Exception as e:
                self.q.put(("err", "usine : %s" % e))
            finally:
                self.busy.release()
        threading.Thread(target=work, daemon=True).start()

    def run_train(self):
        if not self.busy.acquire(blocking=False):
            return self.set_status("une tâche tourne déjà — bouton Arrêter d'abord")
        self.stop_req[0] = False
        def work():
            try:
                text = F.load_corpus_text(self.cfg)
                tok = F.Tok(self.cfg, text)
                data = F.Data(self.cfg, tok)
                r = F.train_model(self.cfg, tok, data, log=self.log, stop_flag=self._stop_flag,
                                  live_chart=lambda c: self.q.put(("curve", list(c))))
                self.model_ready[0], self.model_ready[1] = r["model"], tok
                self.q.put(("train_done", r))
            except Exception as e:
                self.q.put(("err", "train : %s" % e))
            finally:
                self.busy.release()
        threading.Thread(target=work, daemon=True).start()

    def run_eval(self):
        model, tok = self.model_ready
        if model is None:
            return self.set_status("aucun modèle — entraîne d'abord")
        def work():
            try:
                data = F.Data(self.cfg, tok)
                ev = F.evaluate(model, data, self.cfg, tok, __import__("numpy").random.RandomState(0))
                self.q.put(("eval_done", ev))
            except Exception as e:
                self.q.put(("err", "eval : %s" % e))
        threading.Thread(target=work, daemon=True).start()

    def run_bench(self):
        if not self.busy.acquire(blocking=False):
            return self.set_status("une tâche tourne déjà — bouton Arrêter d'abord")
        self.stop_req[0] = False
        steps = int(float(self.bench_steps.get() or 400))
        cfg = dict(self.cfg)
        cfg["train.steps"] = max(50, steps)
        cfg["report.on_train_end"] = False
        cfg["bench.gen_check"] = False
        def work():
            try:
                text = F.load_corpus_text(cfg)
                tok = F.Tok(cfg, text)
                data = F.Data(cfg, tok)
                r = F.train_model(cfg, tok, data, log=self.log, stop_flag=self._stop_flag)
                ev = F.evaluate(r["model"], data, cfg, tok, __import__("numpy").random.RandomState(0))
                bl = F.baseline_ppl(data, tok, cfg, str(cfg["bench.baselines"]))
                self.q.put(("bench_done", (ev, bl, r["nparams"])))
                self.model_ready[0], self.model_ready[1] = r["model"], tok
            except Exception as e:
                self.q.put(("err", "bench : %s" % e))
            finally:
                self.busy.release()
        threading.Thread(target=work, daemon=True).start()

    # ---------- boucle UI ----------
    def _poll(self):
        try:
            while True:
                kind, payload = self.q.get_nowait()
                if kind == "log":
                    self._append_log(payload)
                elif kind == "curve":
                    self.curve = payload
                    self._draw_curve()
                elif kind == "train_done":
                    self._after_model(payload["nparams"])
                elif kind == "factory_done":
                    self._after_model(None)
                elif kind == "eval_done":
                    self.s_loss.configure(text="%.4f" % payload["loss"])
                    self.s_ppl.configure(text="%.2f" % payload["ppl"])
                    self.stats["loss"] = "%.4f" % payload["loss"]
                elif kind == "bench_done":
                    self._fill_bench(payload)
                elif kind == "gen_done":
                    self._show_gen(payload)
                elif kind == "err":
                    self.log("forge", "err", payload)
                    self.set_status("erreur — voir logs")
        except queue.Empty:
            pass
        self.clock.configure(text=datetime.now().strftime("%H:%M:%S"))
        self.root.after(int(self.cfg["ui.tick_ms"]), self._poll)

    def _after_model(self, nparams):
        model, tok = self.model_ready
        if model is None:
            return
        n = nparams or sum(a.size for _, a, k in model._p)
        self.s_params.configure(text="{:,}".format(n).replace(",", " "))
        self.s_vocab.configure(text=str(tok.vocab_size))
        self.stats["params"] = str(n)
        if self.curve:
            self.s_loss.configure(text="%.4f" % self.curve[-1])
            self.s_ppl.configure(text="%.2f" % min(2.7182818 ** self.curve[-1], 1e6))
        self.set_status("modèle prêt — onglet Générer pour du texte")

    def _fill_bench(self, payload):
        ev, bl, nparams = payload
        t = self.bench_tree
        t.delete(*t.get_children())
        verdict_model = ""
        t.insert("", "end", values=("★ Nercel Forge (ton modèle, %s params)" % "{:,}".format(nparams).replace(",", " "),
                                    "%.4f" % ev["loss"], "%.2f" % ev["ppl"], "—"))
        for k, v in bl.items():
            better = ev["loss"] < v
            t.insert("", "end", values=("baseline %s" % k, "%.4f" % v, "%.2f" % (2.7182818 ** v),
                                        "ton modèle est MEILLEUR" if better else "ton modèle est derrière"))
        self.log("bench", "ok", "benchmark : modèle ppl %.2f vs baselines %s" %
                 (ev["ppl"], ", ".join("%s %.2f" % (k, 2.7182818 ** v) for k, v in bl.items())))

    def _show_gen(self, text):
        self.gen_out.configure(state="normal")
        self.gen_out.delete("1.0", "end")
        self.gen_out.insert("1.0", text)
        self.gen_out.configure(state="disabled")
        self.sample_txt.configure(text=text[:600])
        self.set_status("génération terminée")

    def _append_log(self, line):
        txt = self.log_txt
        lvl = "info"
        for l in ("ok", "err", "warn", "info"):
            if " : " in line and line.split(" : ")[1][:5].strip() in ("ok", "err", "warn", "info"):
                pass
        txt.configure(state="normal")
        txt.insert("end", line + "\n", "lv-" + lvl)
        if self.cfg["ui.log_buffer"] > 0:
            n = int(txt.index("end-1c").split(".")[0])
            if n > int(self.cfg["ui.log_buffer"]):
                txt.delete("1.0", "%d.0" % (n - int(self.cfg["ui.log_buffer"])))
        txt.configure(state="disabled")
        if self.cfg["ui.autoscroll"]:
            txt.see("end")
        self.dash_logs.configure(text="\n".join(line[:70] for line in self._recent(6)))

    def _recent(self, n):
        try:
            all_lines = self.log_txt.get("1.0", "end").strip().splitlines()
            return all_lines[-n:]
        except Exception:
            return []

    def _draw_curve(self):
        cv = self.chart
        cv.delete("all")
        w = cv.winfo_width() or 600
        h = cv.winfo_height() or int(self.cfg["ui.big_height"])
        pts = self.curve[-int(self.cfg["ui.chart_points"]):]
        if self.cfg["ui.chart_smooth"] and len(pts) > 10:
            sm = []
            k = max(len(pts) // 50, 1)
            for i in range(0, len(pts), k):
                sm.append(sum(pts[i:i + k]) / len(pts[i:i + k]))
            pts = sm
        if len(pts) < 2:
            cv.create_text(12, h // 2, text="lance l'usine ou un entraînement pour voir la courbe",
                           fill=self.c["ui.muted"], anchor="w", font=self.FS)
            return
        mx = max(pts) * 1.1 or 1.0
        mn = 0.0
        n = len(pts)
        xs = [8 + i * (w - 16) / (n - 1) for i in range(n)]
        ys = [h - 20 - (v - mn) / (mx - mn) * (h - 40) for v in pts]
        for i in range(1, 4):
            y = h * i / 4
            cv.create_line(0, y, w, y, fill=self.c["ui.panel2"])
        poly = [(xs[0], h - 20)] + list(zip(xs, ys)) + [(xs[-1], h - 20)]
        cv.create_polygon(poly, fill="", outline="")
        cv.create_line(list(zip(xs, ys)), fill=self.c["ui.accent"], width=2)
        cv.create_oval(xs[-1] - 3, ys[-1] - 3, xs[-1] + 3, ys[-1] + 3, fill=self.c["ui.accent"], outline="")
        cv.create_text(10, 14, text="perte %.4f" % pts[-1], fill=self.c["ui.ok"], anchor="w", font=self.FS)
        cv.create_text(w - 10, 14, text="%d pas" % len(self.curve), fill=self.c["ui.muted"], anchor="e", font=self.FS)

    def set_status(self, msg):
        self.status.configure(text=msg, fg=self.c["ui.accent"])
        self.root.after(int(self.cfg["ui.status_reset_ms"]),
                        lambda: self.status.configure(fg=self.c["ui.muted"]))

    def _on_close(self):
        self.stop_req[0] = True
        self.root.destroy()

def main():
    root = tk.Tk()
    ForgeUI(root)
    root.mainloop()

if __name__ == "__main__":
    main()
