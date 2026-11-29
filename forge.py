#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# ============================================================
#  NERCEL FORGE 1.0 — moteur Transformer numpy
#  Etudie l'architecture des modeles Hugging Face
#  (GPT-2 / GPT-NeoX / LLaMA / Mistral) puis la modernise :
#    RMSNorm (LLaMA), RoPE (LLaMA/Mistral), GQA (Mistral),
#    SwiGLU (LLaMA), bloc parallele (GPT-NeoX), softcap (Gemma),
#    fenetre glissante (Mistral), KV cache, EMA, 6 optimiseurs.
#  100% numpy, un seul fichier, backward manuel verifie.
#  CLI : forge.py train | generate | benchmark | options | factory
# ============================================================
import argparse, json, math, os, sys, time

try:
    import numpy as np
except Exception:
    print("numpy absent. Fais :  pip install numpy")
    sys.exit(1)

VERSION = "1.0"

# ============================================================
#  REGISTRE DES OPTIONS (lu par l'app desktop et le CLI)
#  (cle, type, defaut, bornes_ou_choix, description)
# ============================================================
OPTIONS = []
def _o(key, typ, default, spec=None, desc=""):
    OPTIONS.append((key, typ, default, spec, desc))

# ---- model.* : architecture (equivalent GPT2Config / LlamaConfig) ----
_o("model.d_model", "int", 64, (8, 1024), "Dimension cachée (hidden_size)")
_o("model.n_layers", "int", 2, (1, 32), "Nombre de blocs (n_layer)")
_o("model.n_heads", "int", 4, (1, 32), "Têtes d'attention (n_head)")
_o("model.n_kv_heads", "int", 2, (0, 32), "Têtes KV partagées GQA (0=auto)")
_o("model.dim_head", "int", 0, (0, 256), "Dimension par tête (0=d_model/n_heads)")
_o("model.d_ff", "int", 0, (0, 8192), "Dimension FFN (0=d_model*ffn_mult)")
_o("model.ffn_mult", "float", 4.0, (0.5, 16.0), "Multiplicateur FFN (intermediate_size)")
_o("model.max_seq_len", "int", 192, (32, 4096), "Contexte max (max_position_embeddings)")
_o("model.vocab_size", "int", 0, (0, 100000), "Taille vocab (0=auto du corpus)")
_o("model.pad_vocab_multiple", "int", 8, (1, 256), "Arrondit le vocab (alignement)")
_o("model.pos_type", "choice", "rope", ["rope", "sinus", "learned", "alibi", "none"], "RoPE (LLaMA) / sinus (GPT-2) / apprises / ALiBi")
_o("model.rope_base", "int", 10000, (100, 1000000), "theta RoPE (rope_theta)")
_o("model.rope_pct", "float", 1.0, (0.1, 1.0), "Part des dims rotées (rotary_pct)")
_o("model.rope_scaling", "choice", "none", ["none", "linear"], "Extension de contexte")
_o("model.rope_scale_factor", "float", 1.0, (0.25, 8.0), "Facteur d'échelle linéaire")
_o("model.alibi_slope_max", "float", 8.0, (1.0, 64.0), "Pente ALiBi max")
_o("model.norm_type", "choice", "rms", ["rms", "layer"], "RMSNorm (LLaMA) ou LayerNorm (GPT-2)")
_o("model.norm_eps", "float", 1e-5, (1e-8, 1e-2), "epsilon des normes")
_o("model.norm_position", "choice", "pre", ["pre", "post"], "Pre-norm (moderne) ou post-norm (original)")
_o("model.norm_affine", "bool", True, None, "Normes avec poids appris")
_o("model.qk_norm", "bool", False, None, "Norme RMS sur Q et K")
_o("model.qk_norm_eps", "float", 1e-6, (1e-9, 1e-3), "epsilon QK-norm")
_o("model.act", "choice", "gelu", ["gelu", "gelu_tanh", "silu", "relu", "relu6"], "Activation FFN")
_o("model.mlp_type", "choice", "dense", ["dense", "gated"], "Dense (GPT-2) ou SwiGLU (LLaMA)")
_o("model.parallel_block", "bool", False, None, "Attn+FFN parallèles (GPT-NeoX)")
_o("model.attn_bias", "bool", False, None, "Biais sur Q/K/V")
_o("model.proj_bias", "bool", False, None, "Biais sur la projection de sortie")
_o("model.mlp_bias", "bool", False, None, "Biais FFN")
_o("model.emb_bias", "bool", False, None, "Biais d'embedding")
_o("model.tie_weights", "bool", True, None, "Partager embedding et lm_head")
_o("model.causal", "bool", True, None, "Masque causal (autorégressif)")
_o("model.sliding_window", "int", 0, (0, 2048), "Fenêtre glissante SWA (Mistral, 0=off)")
_o("model.attn_softcap", "float", 0.0, (0.0, 100.0), "Softcap scores d'attention (Gemma)")
_o("model.logit_softcap", "float", 0.0, (0.0, 100.0), "Softcap logits finaux (Gemma)")
_o("model.scale_qk", "float", 1.0, (0.25, 4.0), "Facteur d'échelle QK")
_o("model.resid_scale", "float", 1.0, (0.25, 4.0), "Échelle des résidus")
_o("model.emb_scale", "float", 1.0, (0.25, 4.0), "Échelle de l'embedding")
_o("model.mask_neg", "float", -1e9, (-1e10, -1.0), "Valeur du masque")
_o("model.attn_impl", "choice", "naive", ["naive", "chunked"], "Attention naïve ou par blocs")
_o("model.chunk_size", "int", 64, (16, 512), "Taille de bloc (chunked)")
_o("model.softmax_impl", "choice", "stable", ["stable", "fast"], "Softmax stable ou rapide")
_o("model.kv_cache", "bool", True, None, "KV cache pour la génération")
_o("model.rope_cache", "bool", True, None, "Pré-calcul des angles RoPE")
_o("model.dropout", "float", 0.0, (0.0, 0.9), "Dropout résiduel")
_o("model.attn_dropout", "float", 0.0, (0.0, 0.9), "Dropout attention")
_o("model.ffn_dropout", "float", 0.0, (0.0, 0.9), "Dropout FFN")
_o("model.emb_dropout", "float", 0.0, (0.0, 0.9), "Dropout embedding")
_o("model.head_dropout", "float", 0.0, (0.0, 0.9), "Dropout par tête")
_o("model.init_type", "choice", "normal", ["normal", "uniform", "xavier"], "Schéma d'initialisation")
_o("model.init_std", "float", 0.02, (0.001, 0.2), "Écart-type d'init")
_o("model.bias_init_zero", "bool", True, None, "Biais initialisés à zéro")
_o("model.bos_id", "int", 1, (0, 255), "Id du token <bos>")
_o("model.eos_id", "int", 2, (0, 255), "Id du token <eos>")
_o("model.pad_id", "int", 0, (0, 255), "Id du token <pad>")
_o("model.unk_id", "int", 3, (0, 255), "Id du token <unk>")

# ---- data.* : corpus et tokenisation ----
_o("data.corpus", "choice", "integre-fr", ["integre-fr", "integre-code", "integre-mixte", "custom"], "Corpus d'entraînement")
_o("data.corpus_path", "str", "", None, "Chemin du corpus custom (txt)")
_o("data.max_chars", "int", 200000, (1000, 10000000), "Nombre max de caractères chargés")
_o("data.tokenizer", "choice", "char", ["char", "byte", "word"], "Tokeniseur : caractère / octet / mots")
_o("data.lowercase", "bool", False, None, "Tout en minuscules")
_o("data.strip_accents", "bool", False, None, "Retirer les accents")
_o("data.normalize_ws", "bool", True, None, "Normaliser les espaces")
_o("data.keep_punct", "bool", True, None, "Garder la ponctuation")
_o("data.replace_digits", "bool", False, None, "Remplacer les chiffres par 0")
_o("data.extra_chars", "str", "", None, "Caractères ajoutés au vocab")
_o("data.banned_chars", "str", "", None, "Caractères supprimés du texte")
_o("data.vocab_min_freq", "int", 2, (1, 100), "Fréquence min (mode word)")
_o("data.cap_vocab", "int", 0, (0, 100000), "Plafond de vocab (0=off)")
_o("data.word_fallback_unk", "bool", True, None, "Mots rares -> <unk>")
_o("data.add_bos", "bool", False, None, "Ajouter <bos> à chaque ligne")
_o("data.add_eos", "bool", False, None, "Ajouter <eos> à chaque ligne")
_o("data.sep_token", "str", "\n", None, "Séparateur de lignes")
_o("data.min_line_len", "int", 0, (0, 1000), "Ignorer les lignes plus courtes")
_o("data.max_line_len", "int", 0, (0, 10000), "Tronquer les lignes longues")
_o("data.dedup_lines", "bool", True, None, "Supprimer les doublons")
_o("data.shuffle_lines", "bool", True, None, "Mélanger les lignes")
_o("data.reverse_text", "bool", False, None, "Inverser le texte (expérimental)")
_o("data.aug_swap", "bool", False, None, "Augmentation : échange de caractères")
_o("data.aug_swap_p", "float", 0.05, (0.0, 0.5), "Probabilité d'échange")
_o("data.aug_drop", "bool", False, None, "Augmentation : suppression de caractères")
_o("data.aug_drop_p", "float", 0.05, (0.0, 0.5), "Probabilité de suppression")
_o("data.aug_dup", "bool", False, None, "Augmentation : duplication de lignes")
_o("data.aug_dup_p", "float", 0.1, (0.0, 1.0), "Probabilité de duplication")
_o("data.train_ratio", "float", 0.9, (0.5, 0.99), "Part d'entraînement")
_o("data.eval_holdout_last", "bool", True, None, "Validation = fin du texte")
_o("data.cache_tokens", "bool", True, None, "Cache RAM des tokens")
_o("data.data_seed", "int", 7, (0, 999999), "Graine du mélange de données")

# ---- train.* : boucle d'entraînement ----
_o("train.steps", "int", 400, (1, 1000000), "Nombre de pas d'entraînement")
_o("train.batch_size", "int", 8, (1, 256), "Séquences par pas")
_o("train.seq_len", "int", 64, (8, 2048), "Longueur de séquence")
_o("train.lr", "float", 3e-3, (1e-6, 1.0), "Taux d'apprentissage initial")
_o("train.lr_min_ratio", "float", 0.1, (0.0, 1.0), "LR final = lr * ratio")
_o("train.warmup_steps", "int", 20, (0, 100000), "Préchauffage linéaire")
_o("train.scheduler", "choice", "cosine", ["constant", "cosine", "linear", "step", "exp"], "Planification du LR")
_o("train.cosine_cycles", "float", 1.0, (0.25, 8.0), "Cycles de cosinus")
_o("train.step_every", "int", 100, (1, 100000), "Période du scheduler step")
_o("train.step_gamma", "float", 0.5, (0.01, 0.99), "Multiplicateur du scheduler step")
_o("train.exp_k", "float", 0.002, (0.00001, 0.1), "Décroissance exponentielle")
_o("train.optimizer", "choice", "adamw", ["adam", "adamw", "sgd", "momentum", "rmsprop", "lion"], "Optimiseur")
_o("train.beta1", "float", 0.9, (0.0, 0.999), "beta1 (adam/lion)")
_o("train.beta2", "float", 0.95, (0.0, 0.9999), "beta2 (adam)")
_o("train.adam_eps", "float", 1e-8, (1e-12, 1e-4), "epsilon adam")
_o("train.amsgrad", "bool", False, None, "Adam AMSGrad")
_o("train.weight_decay", "float", 0.01, (0.0, 1.0), "Décroissance de poids (adamw/lion)")
_o("train.wd_no_emb", "bool", True, None, "Pas de décroissance sur normes/emb")
_o("train.momentum", "float", 0.9, (0.0, 0.999), "Momentum (sgd/rmsprop)")
_o("train.nesterov", "bool", True, None, "Nesterov (momentum)")
_o("train.rmsprop_rho", "float", 0.9, (0.0, 0.999), "rho rmsprop")
_o("train.lion_lr_mult", "float", 0.2, (0.01, 1.0), "LR multiplier pour Lion")
_o("train.grad_clip", "float", 1.0, (0.0, 100.0), "Clip de norme du gradient (0=off)")
_o("train.clip_by_value", "float", 0.0, (0.0, 100.0), "Clip par valeur (0=off)")
_o("train.grad_noise", "float", 0.0, (0.0, 1.0), "Bruit sur les gradients")
_o("train.grad_accum", "int", 1, (1, 32), "Accumulation de gradients")
_o("train.grad_skip_nan", "bool", True, None, "Ignorer un pas avec NaN")
_o("train.seed", "int", 1234, (0, 999999), "Graine d'entraînement")
_o("train.shuffle", "bool", True, None, "Mélanger les fenêtres")
_o("train.drop_last", "bool", True, None, "Batch incomplets jetés")
_o("train.window_jitter", "int", 0, (0, 256), "Décalage aléatoire des fenêtres")
_o("train.curriculum", "bool", False, None, "Seq_len croissante (curriculum)")
_o("train.curriculum_start", "int", 32, (8, 512), "Seq_len de départ du curriculum")
_o("train.label_smoothing", "float", 0.0, (0.0, 0.5), "Lissage d'étiquettes")
_o("train.z_loss", "float", 0.0, (0.0, 1e-2), "Pénalité logsumexp (z-loss)")
_o("train.ema_decay", "float", 0.0, (0.0, 0.9999), "EMA des poids (0=off)")
_o("train.ema_start", "int", 50, (0, 1000000), "Pas de départ de l'EMA")
_o("train.eval_every", "int", 50, (0, 100000), "Évaluer tous les N pas")
_o("train.eval_steps", "int", 5, (1, 200), "Batches d'évaluation")
_o("train.eval_on_train_too", "bool", False, None, "Évaluer aussi sur le train")
_o("train.log_every", "int", 10, (1, 10000), "Log tous les N pas")
_o("train.early_stop_loss", "float", 0.0, (0.0, 10.0), "Arrêt si perte < seuil (0=off)")
_o("train.early_stop_patience", "int", 5, (1, 100), "Évals sans progrès avant arrêt")
_o("train.restore_best", "bool", False, None, "Restaurer le meilleur modèle")
_o("train.time_limit_s", "int", 0, (0, 86400), "Limite de temps en secondes (0=off)")
_o("train.checkpoint_every", "int", 0, (0, 100000), "Checkpoint tous les N pas (0=off)")
_o("train.save_optimizer", "bool", True, None, "Sauver l'état de l'optimiseur")
_o("train.log_to_csv", "bool", False, None, "Journaliser la perte en CSV")
_o("train.log_csv_file", "str", "loss_curve.csv", None, "Chemin du CSV de perte")
_o("train.best_ckpt_file", "str", "best.npz", None, "Checkpoint du meilleur modèle")

# ---- gen.* : génération ----
_o("gen.max_new_tokens", "int", 120, (1, 4096), "Tokens générés max")
_o("gen.min_new_tokens", "int", 1, (1, 4096), "Tokens générés min")
_o("gen.temperature", "float", 0.9, (0.01, 3.0), "Température")
_o("gen.temperature_last", "bool", False, None, "Température après top-k/top-p")
_o("gen.top_k", "int", 0, (0, 1000), "Top-k (0=off)")
_o("gen.top_p", "float", 1.0, (0.0, 1.0), "Top-p nucleus (1=off)")
_o("gen.min_p", "float", 0.0, (0.0, 1.0), "Min-p (0=off)")
_o("gen.typical_p", "float", 1.0, (0.0, 1.0), "Typical sampling (1=off)")
_o("gen.repetition_penalty", "float", 1.0, (1.0, 2.0), "Pénalité de répétition")
_o("gen.frequency_penalty", "float", 0.0, (0.0, 2.0), "Pénalité de fréquence")
_o("gen.presence_penalty", "float", 0.0, (0.0, 2.0), "Pénalité de présence")
_o("gen.no_repeat_ngram", "int", 0, (0, 10), "Interdire les n-grammes répétés")
_o("gen.greedy", "bool", False, None, "Déterministe (argmax)")
_o("gen.beam", "int", 1, (1, 8), "Beam search (1=sampling)")
_o("gen.length_penalty", "float", 1.0, (0.0, 3.0), "Pénalité de longueur beam")
_o("gen.n_samples", "int", 1, (1, 16), "Nombre de générations")
_o("gen.dither", "float", 0.0, (0.0, 1.0), "Bruit uniforme sur les logits")
_o("gen.ban_bos", "bool", True, None, "Interdire <bos> en sortie")
_o("gen.stop_on_eos", "bool", True, None, "Arrêter à <eos>")
_o("gen.stop_strings", "str", "", None, "Chaînes d'arrêt (séparées par |)")
_o("gen.strip_trailing_ws", "bool", True, None, "Nettoyer la fin")
_o("gen.echo_prompt", "bool", True, None, "Afficher le prompt dans le résultat")
_o("gen.prefix", "str", "", None, "Préfixe ajouté au prompt")
_o("gen.suffix", "str", "", None, "Suffixe ajouté au prompt")
_o("gen.max_prompt_tokens", "int", 256, (8, 4096), "Prompt tronqué à N tokens")
_o("gen.gen_seed", "int", 99, (0, 999999), "Graine de génération")
_o("gen.show_top_probs", "int", 0, (0, 20), "Afficher les top-N probas du 1er token")

# ---- agent.* : usine agentique ----
_o("agent.count", "int", 4, (1, 12), "Nombre d'agents de l'usine")
_o("agent.roles", "str", "tokeniseur,architecte,entraineur,evaluateur,generateur", None, "Rôles dans l'ordre de la chaîne")
_o("agent.parallel", "bool", False, None, "Étapes en parallèle")
_o("agent.max_parallel", "int", 2, (1, 8), "Étapes parallèles max")
_o("agent.retries", "int", 1, (0, 10), "Réessais par étape")
_o("agent.retry_backoff", "float", 1.5, (1.0, 10.0), "Attente multipliée entre essais")
_o("agent.timeout_s", "int", 600, (10, 86400), "Timeout par étape (s)")
_o("agent.stop_on_error", "bool", True, None, "Arrêter l'usine sur erreur")
_o("agent.pause_between_ms", "int", 150, (0, 10000), "Pause entre étapes (ms)")
_o("agent.log_level", "choice", "info", ["debug", "info", "warn", "error"], "Niveau de log")
_o("agent.verbose", "bool", True, None, "Logs détaillés")
_o("agent.auto_train", "bool", True, None, "L'usine entraîne le modèle")
_o("agent.auto_eval", "bool", True, None, "L'usine évalue le modèle")
_o("agent.auto_export", "bool", True, None, "L'usine exporte le checkpoint")
_o("agent.train_steps_cap", "int", 2000, (1, 1000000), "Plafond de pas pour l'usine")
_o("agent.eval_metric", "choice", "ppl", ["ppl", "loss"], "Métrique de l'évaluateur")
_o("agent.baseline_compare", "bool", True, None, "Comparer aux baselines")
_o("agent.promote_best", "bool", True, None, "Promouvoir le meilleur run")
_o("agent.save_reports", "bool", True, None, "Rapports écrits sur disque")
_o("agent.report_dir", "str", "reports", None, "Dossier des rapports")
_o("agent.memory_window", "int", 400, (10, 5000), "Lignes de mémoire de l'usine")
_o("agent.output_lang", "choice", "fr", ["fr", "en", "code"], "Langue de sortie")
_o("agent.agent_seed", "int", 5, (0, 999999), "Graine de l'usine")
_o("agent.health_check", "bool", True, None, "Vérif du modèle avant chaque étape")
_o("agent.chart", "bool", True, None, "Courbe de perte en direct")
_o("agent.notify_status", "bool", True, None, "Statuts étape par étape")

# ---- ckpt.* : checkpoints ----
_o("ckpt.dir", "str", "checkpoints", None, "Dossier des checkpoints")
_o("ckpt.format", "choice", "npz", ["npz"], "Format de sauvegarde")
_o("ckpt.keep_last", "int", 3, (1, 50), "Checkpoints conservés")
_o("ckpt.auto_resume", "bool", False, None, "Reprendre le dernier checkpoint")
_o("ckpt.resume_file", "str", "", None, "Checkpoint précis à reprendre")
_o("ckpt.export_config_json", "bool", True, None, "Exporter config.json")
_o("ckpt.float_precision", "choice", "float32", ["float32", "float16"], "Précision des poids exportés")

# ---- bench.* : benchmark ----
_o("bench.baselines", "choice", "all", ["all", "unigram", "bigram", "random", "none"], "Baselines à comparer")
_o("bench.eval_steps", "int", 20, (1, 500), "Batches pour l'évaluation")
_o("bench.metric", "choice", "both", ["both", "ppl", "loss"], "Métrique affichée")
_o("bench.topk_probe", "int", 5, (1, 50), "Précision top-k")
_o("bench.gen_check", "bool", True, None, "Échantillon de contrôle généré")
_o("bench.gen_tokens", "int", 60, (10, 500), "Tokens de l'échantillon")
_o("bench.decimals", "int", 4, (2, 8), "Décimales des scores")

# ---- report.* : rapports ----
_o("report.save_loss_curve", "bool", True, None, "Sauver la courbe de perte")
_o("report.format", "choice", "csv", ["csv", "tsv", "md", "txt"], "Format du rapport")
_o("report.file", "str", "loss_curve", None, "Nom du rapport")
_o("report.dir", "str", "reports", None, "Dossier des rapports")
_o("report.decimals", "int", 4, (2, 8), "Décimales des valeurs")
_o("report.include_config", "bool", True, None, "Inclure la config")
_o("report.include_timing", "bool", True, None, "Inclure les temps")
_o("report.on_eval", "bool", True, None, "Rapport à chaque éval")
_o("report.on_train_end", "bool", True, None, "Rapport final")

# ---- vs.* : bridge VS Code ----
_o("vs.presets_dir", "str", "~/.nercel-forge/presets", None, "Dossier des presets partagés")
_o("vs.preset_indent", "int", 2, (0, 8), "Indentation du JSON")
_o("vs.default_preset", "str", "demo-mini", None, "Preset par défaut")
_o("vs.cli_python", "str", "python3", None, "Interpréteur des commandes")
_o("vs.cli_train_cmd", "str", "forge.py train --preset {preset}", None, "Commande d'entraînement")
_o("vs.cli_gen_cmd", "str", "forge.py generate --preset {preset} --prompt {prompt}", None, "Commande de génération")
_o("vs.cli_bench_cmd", "str", "forge.py benchmark --preset {preset}", None, "Commande de benchmark")
_o("vs.watch_presets", "bool", True, None, "Recharger les presets modifiés")
_o("vs.autosave_on_change", "bool", False, None, "Exporter le preset à chaque changement")
_o("vs.export_on_train", "bool", False, None, "Exporter le preset à l'entraînement")
_o("vs.snippet_prefix", "str", "nforge", None, "Préfixe des snippets")
_o("vs.snippet_scope", "str", "python,json", None, "Langages des snippets")
_o("vs.quick_pick_limit", "int", 20, (5, 100), "Limite du quick pick")
_o("vs.log_to_file", "bool", True, None, "Log du bridge en fichier")
_o("vs.log_file", "str", "vscode-bridge.log", None, "Fichier de log du bridge")

# ---- ui.* : apparence de l'app ----
_o("ui.theme", "choice", "grafana-dark", ["grafana-dark", "midnight", "mint-light", "high-contrast"], "Thème de couleurs")
_o("ui.bg", "str", "#111217", None, "Fond")
_o("ui.panel", "str", "#181b1f", None, "Panneaux")
_o("ui.panel2", "str", "#1f2226", None, "Sous-panneaux")
_o("ui.border", "str", "#2c3235", None, "Bordures")
_o("ui.txt", "str", "#d8d9dd", None, "Texte")
_o("ui.muted", "str", "#8e9297", None, "Texte atténué")
_o("ui.accent", "str", "#ff8f3a", None, "Accent (boutons)")
_o("ui.accent2", "str", "#5794f2", None, "Accent secondaire")
_o("ui.ok", "str", "#73bf69", None, "Succès")
_o("ui.warn", "str", "#fade4b", None, "Avertissement")
_o("ui.err", "str", "#f2495c", None, "Erreur")
_o("ui.dark_field", "str", "#0c0e11", None, "Fond des champs")
_o("ui.font_family", "choice", "mono", ["mono", "system"], "Police")
_o("ui.font_size", "int", 11, (7, 24), "Taille de police")
_o("ui.font_small", "int", 9, (6, 20), "Petite taille")
_o("ui.font_big", "int", 22, (14, 48), "Grande taille")
_o("ui.font_title", "int", 15, (10, 32), "Titres")
_o("ui.window_w", "int", 1380, (800, 4000), "Largeur de fenêtre")
_o("ui.window_h", "int", 860, (600, 3000), "Hauteur de fenêtre")
_o("ui.tab_default", "choice", "forge", ["forge", "options", "agents", "gen", "bench", "vscode"], "Onglet au démarrage")
_o("ui.tree_row_height", "int", 24, (16, 60), "Hauteur des lignes d'options")
_o("ui.log_buffer", "int", 4000, (100, 100000), "Lignes de log gardées")
_o("ui.autoscroll", "bool", True, None, "Auto-scroll des logs")
_o("ui.tick_ms", "int", 500, (100, 5000), "Rafraîchissement (ms)")
_o("ui.chart_points", "int", 300, (10, 2000), "Points des graphiques")
_o("ui.chart_smooth", "bool", False, None, "Lisser les courbes")
_o("ui.spark_height", "int", 46, (20, 200), "Hauteur mini-graphiques")
_o("ui.big_height", "int", 200, (60, 600), "Hauteur grand graphique")
_o("ui.show_tooltips", "bool", True, None, "Afficher les descriptions")
_o("ui.confirm_actions", "bool", True, None, "Confirmer les actions lourdes")
_o("ui.status_reset_ms", "int", 5000, (1000, 60000), "Durée du message de statut")
_o("ui.show_counters", "bool", True, None, "Afficher les compteurs")
_o("ui.sort_options", "bool", False, None, "Trier les options")
_o("ui.show_types_col", "bool", True, None, "Colonne type")
_o("ui.density", "choice", "confort", ["confort", "compact"], "Densité de l'interface")

_o("model.out_norm", "bool", True, None, "Norme finale avant lm_head")
_o("model.out_scale", "float", 1.0, (0.25, 4.0), "Échelle des logits finaux")
_o("model.emb_norm", "bool", False, None, "Normaliser l'embedding (sans affine)")
_o("model.pos_learn_scale", "float", 1.0, (0.1, 10.0), "Échelle des positions apprises")
_o("model.sinus_base", "float", 10000, (100, 1000000), "Base des positions sinus")
_o("model.sinus_offset", "int", 0, (0, 4096), "Décalage de position sinus")
_o("model.gqa_auto", "bool", False, None, "GQA automatique (nkv = nh/2)")
_o("model.rope_mscale", "float", 1.0, (0.5, 4.0), "mscale RoPE (amplitude)")
_o("model.mlp_clip", "float", 0.0, (0.0, 100.0), "Clip de l'activation FFN (0=off)")
_o("model.resid_clip", "float", 0.0, (0.0, 100.0), "Clip du résidu (0=off)")
_o("model.softmax_eps", "float", 0.0, (0.0, 1e-2), "epsilon du softmax")
_o("train.momentum_decay", "float", 0.0, (0.0, 0.1), "Décroissance du momentum")
_o("train.adam_bias_correction", "bool", True, None, "Correction de biais Adam")
_o("train.lr_min_floor", "float", 0.0, (0.0, 1.0), "LR plancher absolu")
_o("train.warmup_type", "choice", "linear", ["linear", "exp"], "Forme du préchauffage")
_o("train.batch_growth_steps", "int", 0, (0, 100000), "Double le batch tous les N pas (0=off)")
_o("train.loss_scale", "float", 1.0, (0.01, 100.0), "Échelle de la perte")
_o("train.eval_first", "bool", True, None, "Évaluation initiale au pas 0")
_o("train.log_lr", "bool", True, None, "Afficher le LR dans les logs")
_o("data.sort_by_len", "bool", False, None, "Trier les lignes par longueur")
_o("data.strip_lines", "bool", True, None, "Nettoyer les espaces en début/fin")
_o("data.min_word_len", "int", 0, (0, 20), "Mots plus courts -> <unk> (mode word)")
_o("data.cap_line_count", "int", 0, (0, 1000000), "Nombre max de lignes (0=off)")
_o("data.aug_case", "bool", False, None, "Augmentation : inversion de casse")
_o("data.aug_case_p", "float", 0.1, (0.0, 0.5), "Probabilité d'inversion de casse")
_o("data.pad_char", "str", "", None, "Remplace les retours à la ligne (si non vide)")
_o("gen.eos_bias", "float", 0.0, (-10.0, 10.0), "Biais appliqué au token <eos>")
_o("gen.allow_unk", "bool", False, None, "Autoriser <unk> en sortie")
_o("gen.top_a", "float", 0.0, (0.0, 1.0), "Top-a sampling (0=off)")
_o("agent.chart_every", "int", 25, (1, 1000), "Rafraîchir la courbe tous les N logs")
_o("agent.report_role_details", "bool", True, None, "Logs détaillés par rôle")
_o("agent.verify_outputs", "bool", True, None, "Vérifier les sorties de chaque étape")
_o("agent.fail_fast_steps", "int", 0, (0, 100000), "Stopper si pas de progrès après N pas")
_o("ckpt.prefix", "str", "ckpt", None, "Préfixe des checkpoints")
_o("ckpt.timestamped", "bool", False, None, "Nom horodaté des checkpoints")
_o("bench.gen_temp", "float", 0.8, (0.01, 3.0), "Température de l'échantillon de contrôle")
_o("bench.baseline_seed", "int", 0, (0, 999999), "Graine du sous-échantillon baselines")
_o("report.timestamp", "bool", True, None, "Horodater les rapports")
_o("report.append_mode", "bool", False, None, "Ajouter au rapport existant")
_o("vs.ext_name", "str", "nercel-forge", None, "Identifiant de l'extension VS Code")
_o("vs.ext_publisher", "str", "nercel", None, "Éditeur de l'extension VS Code")
_o("ui.accent_fg", "str", "#111217", None, "Texte des boutons accent")
_o("ui.tab_pad", "int", 11, (4, 30), "Padding des onglets")
_o("ui.log_font_size", "int", 9, (6, 20), "Taille de police des logs")

SECTIONS = ["model", "data", "train", "gen", "agent", "ckpt", "bench", "report", "vs", "ui"]
DEFAULTS = {k: d for k, t, d, s, h in OPTIONS}

def build_cfg(overrides=None):
    cfg = dict(DEFAULTS)
    if overrides:
        for k, v in overrides.items():
            if k in cfg:
                cfg[k] = v
    return cfg

def options_count():
    return len(OPTIONS)

# ============================================================
#  CORPUS INTEGRES
# ============================================================
_SUJETS = ["le chat", "le robot", "l'usine", "l'agent", "le modele", "la forge", "le data", "le code"]
_VERBES = ["regarde", "apprend", "construit", "cherche", "prepare", "lance", "ecrit", "teste"]
_OBJETS = ["un modele", "un agent", "une matrice", "un tensor", "un checkpoint", "une donnee", "un prompt", "un rapport"]
_LIEUX = ["dans le bureau", "sur le serveur", "dans la forge", "dans le notebook", "sur le disque"]
_FINS = ["avec attention", "avec precision", "sans erreur", "avec un score eleve", "sans perte", "avec un bon gradient"]

def _corpus_fr(n_lines=1400, seed=11):
    rng = np.random.RandomState(seed)
    lines = []
    for _ in range(n_lines):
        s = str(rng.choice(_SUJETS)); v = str(rng.choice(_VERBES)); o = str(rng.choice(_OBJETS))
        l = str(rng.choice(_LIEUX)); f = str(rng.choice(_FINS))
        t = rng.randint(4)
        if t == 0: lines.append("%s %s %s %s." % (s, v, o, l))
        elif t == 1: lines.append("%s %s %s %s %s." % (s, v, o, l, f))
        elif t == 2: lines.append("Quand %s %s %s, %s apprend vite." % (s, v, o, s))
        else: lines.append("%s %s %s et %s %s." % (s, v, o, s, f))
    lines.append("")
    return "\n".join(lines)

def _corpus_code(n_lines=500, seed=3):
    rng = np.random.RandomState(seed)
    lines = ["import numpy as np", "", "def train(model, data, steps):"]
    for _ in range(n_lines):
        r = rng.randint(6)
        if r == 0: lines.append("    x = data[np.random.randint(len(data))]")
        elif r == 1: lines.append("    loss = model.loss(x)")
        elif r == 2: lines.append("    grad = model.grad(loss)")
        elif r == 3: lines.append("    model.step(grad)")
        elif r == 4: lines.append("    if loss < best:")
        else: lines.append("        best = loss")
    lines.append("    return best")
    lines.append("")
    return "\n".join(lines)

def load_corpus_text(cfg):
    which = cfg["data.corpus"]
    if which == "integre-fr":
        text = _corpus_fr(seed=int(cfg["data.data_seed"]))
    elif which == "integre-code":
        text = _corpus_code(seed=int(cfg["data.data_seed"]))
    elif which == "integre-mixte":
        text = _corpus_fr(seed=int(cfg["data.data_seed"])) + "\n" + _corpus_code(seed=int(cfg["data.data_seed"]) + 1)
    else:
        p = os.path.expanduser(cfg["data.corpus_path"])
        if not p or not os.path.exists(p):
            raise ValueError("corpus custom introuvable : %s" % p)
        with open(p, "r", encoding="utf-8", errors="replace") as f:
            text = f.read()
    text = text[: int(cfg["data.max_chars"])]
    if cfg["data.lowercase"]:
        text = text.lower()
    if cfg["data.strip_accents"]:
        for a, b in (("é", "e"), ("è", "e"), ("ê", "e"), ("à", "a"), ("ç", "c"), ("ù", "u"), ("î", "i"), ("ô", "o")):
            text = text.replace(a, b)
    if cfg["data.replace_digits"]:
        text = "".join("0" if c.isdigit() else c for c in text)
    for c in cfg["data.banned_chars"]:
        text = text.replace(c, "")
    if cfg["data.normalize_ws"]:
        while "  " in text:
            text = text.replace("  ", " ")
    sep = cfg["data.sep_token"] or "\n"
    lines = text.split(sep)
    if cfg["data.strip_lines"]:
        lines = [l.strip() for l in lines]
    if cfg["data.min_line_len"]:
        lines = [l for l in lines if len(l) >= int(cfg["data.min_line_len"])]
    if cfg["data.max_line_len"]:
        lines = [l[: int(cfg["data.max_line_len"])] for l in lines]
    if cfg["data.cap_line_count"]:
        lines = lines[: int(cfg["data.cap_line_count"])]
    if cfg["data.dedup_lines"]:
        seen = set(); out = []
        for l in lines:
            if l not in seen:
                seen.add(l); out.append(l)
        lines = out
    if cfg["data.sort_by_len"]:
        lines = sorted(lines, key=len)
    if cfg["data.aug_case"]:
        a = np.random.RandomState(int(cfg["data.data_seed"]) + 2)
        lines = ["".join(c.upper() if a.rand() < cfg["data.aug_case_p"] else c for c in l) for l in lines]
    if cfg["data.aug_dup"]:
        extra = [l for l in lines if l and np.random.rand() < cfg["data.aug_dup_p"]]
        lines = lines + extra
    if cfg["data.shuffle_lines"]:
        np.random.seed(int(cfg["data.data_seed"]) + 1)
        np.random.shuffle(lines)
    if cfg["data.reverse_text"]:
        lines = [l[::-1] for l in lines]
    if cfg["data.pad_char"]:
        text = (cfg["data.pad_char"]).join(lines)
    else:
        text = sep.join(lines)
    if cfg["data.tokenizer"] == "word" and cfg["data.min_word_len"]:
        import re
        mw = int(cfg["data.min_word_len"])
        text = re.sub(r"\b\w{1,%d}\b" % (mw - 1), "<unk>", text)
    return text

# ============================================================
#  TOKENISEUR (char / byte / word)
# ============================================================
SPECIALS = ["<pad>", "<bos>", "<eos>", "<unk>"]

class Tok:
    def __init__(self, cfg, text):
        self.mode = cfg["data.tokenizer"]
        if self.mode == "byte":
            alphabet = [chr(i) for i in range(256)]
        elif self.mode == "word":
            import re
            words = {}
            for w in re.findall(r"\w+|[^\w\s]", text):
                words[w] = words.get(w, 0) + 1
            cand = [w for w, c in words.items() if c >= int(cfg["data.vocab_min_freq"])]
            cand.sort(key=lambda w: -words[w])
            if cfg["data.cap_vocab"]:
                cand = cand[: int(cfg["data.cap_vocab"])]
            for c in cfg["data.extra_chars"]:
                if c not in cand:
                    cand.append(c)
            alphabet = cand
        else:
            alphabet = sorted(set(text))
            for c in cfg["data.extra_chars"]:
                if c not in alphabet:
                    alphabet.append(c)
            alphabet = [c for c in alphabet if c not in SPECIALS]
        self.stoi, self.itos = {}, []
        for sp in SPECIALS:
            self.stoi[sp] = len(self.itos); self.itos.append(sp)
        for c in alphabet:
            if c not in self.stoi:
                self.stoi[c] = len(self.itos); self.itos.append(c)
        m = int(cfg["model.pad_vocab_multiple"] or 1)
        self.vocab_size = len(self.itos) if m <= 1 else int(math.ceil(len(self.itos) / m) * m)
        self.unk_id = self.stoi.get("<unk>", 3)
        self.bos_id = self.stoi.get("<bos>", 1)
        self.eos_id = self.stoi.get("<eos>", 2)
        self.pad_id = self.stoi.get("<pad>", 0)

    def encode(self, text, add_bos=False, add_eos=False):
        if self.mode == "word":
            import re
            unk = self.unk_id
            ids = [self.stoi.get(w, unk) for w in re.findall(r"\w+|[^\w\s]", text)]
        else:
            unk = self.unk_id
            ids = [self.stoi.get(ch, unk) for ch in text]
        if add_bos:
            ids = [self.bos_id] + ids
        if add_eos:
            ids = ids + [self.eos_id]
        return np.array(ids, dtype=np.int64)

    def decode(self, ids):
        return "".join(self.itos[i] if 0 <= i < len(self.itos) else "?" for i in ids)

# ============================================================
#  ACTIVATIONS (forward + backward exacts)
# ============================================================
def _erf(x):
    s = np.sign(x); ax = np.abs(x)
    t = 1.0 / (1.0 + 0.3275911 * ax)
    y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t) * t * np.exp(-ax * ax)
    return s * y

def act_f(name, x):
    if name == "relu":
        return np.maximum(x, 0.0)
    if name == "relu6":
        return np.clip(x, 0.0, 6.0)
    if name == "silu":
        return x / (1.0 + np.exp(-x))
    if name == "gelu_tanh":
        return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))
    if name == "gelu":
        return 0.5 * x * (1.0 + _erf(x / 1.4142135623))
    raise ValueError(name)

def act_b(name, x, dy):
    if name == "relu":
        return dy * (x > 0)
    if name == "relu6":
        return dy * ((x > 0) & (x < 6))
    if name == "silu":
        s = 1.0 / (1.0 + np.exp(-x))
        return dy * (s + x * s * (1 - s))
    if name == "gelu_tanh":
        t = np.tanh(0.7978845608 * (x + 0.044715 * x ** 3))
        d = 0.5 * (1 + t) + 0.5 * x * (1 - t ** 2) * 0.7978845608 * (1 + 3 * 0.044715 * x ** 2)
        return dy * d
    if name == "gelu":
        inner = x / 1.4142135623
        t = 0.5 * (1 + _erf(inner))
        d = t + x * np.exp(-inner ** 2) / 2.5066282746
        return dy * d
    raise ValueError(name)

def softmax_f(z, axis=-1, eps=0.0):
    zmax = np.max(z, axis=axis, keepdims=True)
    e = np.exp(z - zmax)
    return e / (np.sum(e, axis=axis, keepdims=True) + eps)

def softmax_b(p, dp, axis=-1):
    return p * (dp - np.sum(dp * p, axis=axis, keepdims=True))

def _init(kind, std, shape):
    if kind == "uniform":
        b = math.sqrt(1.0 / max(shape[0], 1))
        return np.random.uniform(-b, b, size=shape)
    if kind == "xavier":
        s = math.sqrt(2.0 / max(shape[0] + shape[1], 1))
        return np.random.normal(0, s, size=shape)
    return np.random.normal(0, std, size=shape)

# ============================================================
#  NORMES
# ============================================================
class RMSNorm:
    def __init__(self, d, cfg, eps=None):
        self.eps = eps if eps is not None else cfg["model.norm_eps"]
        self.affine = bool(cfg["model.norm_affine"])
        self.g = np.ones(d) if self.affine else None
        self.dg = np.zeros(d) if self.affine else None
    def __call__(self, x):
        ms = np.mean(x * x, axis=-1, keepdims=True)
        self.rs = 1.0 / np.sqrt(ms + self.eps)
        self.x = x
        y = x * self.rs
        return y * self.g if self.affine else y
    def back(self, dy):
        x, rs = self.x, self.rs
        if not self.affine:
            w = 1.0
        else:
            w = self.g
            self.dg += np.sum(dy * x * rs, axis=tuple(range(dy.ndim - 1)))
        s = np.sum(dy * w * x, axis=-1, keepdims=True)
        return rs * (dy * w) - (x * (rs ** 3) / x.shape[-1]) * s
    def params(self):
        return [] if not self.affine else [("g", self.g, "norm")]
    def grads(self):
        return [] if not self.affine else [("g", self.dg)]

class LayerNorm:
    def __init__(self, d, cfg):
        self.eps = cfg["model.norm_eps"]
        self.affine = bool(cfg["model.norm_affine"])
        self.g = np.ones(d) if self.affine else None
        self.b = np.zeros(d) if self.affine else None
        self.dg = np.zeros(d) if self.affine else None
        self.db = np.zeros(d) if self.affine else None
    def __call__(self, x):
        self.mu = np.mean(x, axis=-1, keepdims=True)
        xc = x - self.mu
        self.rs = 1.0 / np.sqrt(np.mean(xc * xc, axis=-1, keepdims=True) + self.eps)
        self.xh = xc * self.rs
        return self.xh * self.g + self.b if self.affine else self.xh
    def back(self, dy):
        if self.affine:
            dxh = dy * self.g
            self.dg += np.sum(dy * self.xh, axis=tuple(range(dy.ndim - 1)))
            self.db += np.sum(dy, axis=tuple(range(dy.ndim - 1)))
        else:
            dxh = dy
        return self.rs * (dxh - np.mean(dxh, axis=-1, keepdims=True)
                          - self.xh * np.mean(dxh * self.xh, axis=-1, keepdims=True))
    def params(self):
        return [] if not self.affine else [("g", self.g, "norm"), ("b", self.b, "norm")]
    def grads(self):
        return [] if not self.affine else [("g", self.dg), ("b", self.db)]

# ============================================================
#  ROPE
# ============================================================
class RoPE:
    def __init__(self, dh, cfg):
        self.dh = dh
        pct = float(cfg["model.rope_pct"])
        self.rot = max(2, int(dh * pct) // 2 * 2)
        base = float(cfg["model.rope_base"])
        fac = float(cfg["model.rope_scale_factor"]) if cfg["model.rope_scaling"] == "linear" else 1.0
        inv = 1.0 / (base ** (np.arange(0, self.rot, 2, dtype=np.float64) / self.rot)) * fac
        self.inv = inv  # (rot/2,)
        self.mscale = float(cfg["model.rope_mscale"])
        self.cache = {}
    def angles(self, positions):
        p = np.asarray(positions, dtype=np.float64)
        key = (p[0], p[-1], len(p))
        if self.cache and key in self.cache:
            return self.cache[key]
        th = p[:, None] * self.inv[None, :]     # (T, rot/2)
        cos, sin = np.cos(th) * self.mscale, np.sin(th) * self.mscale
        cos = cos[None, None]                    # (1,1,T,rot/2) pour x (B,H,T,dh)
        sin = sin[None, None]
        if self.cache:
            self.cache.clear()
            self.cache[key] = (cos, sin)
        return cos, sin
    def apply(self, x, pos0):
        # x : (B, H, T, dh) ; rotation par paires sur les self.rot premieres dims
        cos, sin = self.angles(np.arange(pos0, pos0 + x.shape[2]))
        a = x[..., :self.rot:2]
        b = x[..., 1:self.rot:2]
        out = x.copy()
        out[..., :self.rot:2] = a * cos - b * sin
        out[..., 1:self.rot:2] = a * sin + b * cos
        return out
    def back(self, dx, pos0):
        # RoPE est une rotation : la transposee est la rotation d'angle oppose
        cos, sin = self.angles(np.arange(pos0, pos0 + dx.shape[2]))
        a = dx[..., :self.rot:2]
        b = dx[..., 1:self.rot:2]
        out = dx.copy()
        out[..., :self.rot:2] = a * cos + b * sin
        out[..., 1:self.rot:2] = -a * sin + b * cos
        return out

class SinusPos:
    """Positions sinusoidales (original Transformer / GPT-2 style) ajoutees a l'embedding."""
    def __init__(self, d, cfg):
        self.d = d
        base = float(cfg["model.sinus_base"])
        self.off = int(cfg["model.sinus_offset"])
        self.inv = base ** (-np.arange(0, d, 2, dtype=np.float64) / max(d, 2))
    def add(self, x, pos0):
        B, T, d = x.shape
        p = np.arange(pos0 + self.off, pos0 + self.off + T, dtype=np.float64)
        th = p[:, None] * self.inv[None, :]          # (T, d/2)
        y = x.copy()
        y[..., 0::2] += np.sin(th)[:, None, :]
        y[..., 1::2] += np.cos(th)[:, None, :]
        return y  # backward = identite (pas de parametres)

# ============================================================
#  ATTENTION (MHA + GQA + RoPE/ALiBi + softcap + SWA)
# ============================================================
class Attention:
    def __init__(self, d, cfg, rope):
        nh = int(cfg["model.n_heads"])
        nkv = int(cfg["model.n_kv_heads"]) or nh
        if cfg["model.gqa_auto"] and nkv == nh:
            nkv = max(1, nh // 2)
        nkv = max(1, min(nkv, nh))
        if nh % nkv != 0:
            nkv = nh
        self.nh, self.nkv, self.g = nh, nkv, nh // nkv
        dh = int(cfg["model.dim_head"]) or d // nh
        self.dh = dh
        din = nh * dh
        rz = lambda *s: _init(cfg["model.init_type"], cfg["model.init_std"], s)
        zero = lambda *s: np.zeros(s) if cfg["model.bias_init_zero"] else rz(*s)
        self.Wq, self.Wk, self.Wv, self.Wo = rz(d, din), rz(d, nkv * dh), rz(d, nkv * dh), rz(din, d)
        self.bq = self.bk = self.bv = self.bo = None
        if cfg["model.attn_bias"]:
            self.bq, self.bk, self.bv = zero(din), zero(nkv * dh), zero(nkv * dh)
        if cfg["model.proj_bias"]:
            self.bo = zero(d)
        self.rope = rope
        self.qk_norm = None
        if cfg["model.qk_norm"]:
            self.qk_norm = (RMSNorm(dh, cfg, eps=cfg["model.qk_norm_eps"]),
                            RMSNorm(dh, cfg, eps=cfg["model.qk_norm_eps"]))
        self.softcap = cfg["model.attn_softcap"]
        self.win = int(cfg["model.sliding_window"])
        self.mask_neg = cfg["model.mask_neg"]
        self.scale = cfg["model.scale_qk"] / math.sqrt(dh)
        self.chunked = cfg["model.attn_impl"] == "chunked"
        self.chunk_size = int(cfg["model.chunk_size"])
        self.sm_eps = float(cfg["model.softmax_eps"])
        self.alibi = cfg["model.pos_type"] == "alibi"
        self.causal = bool(cfg["model.causal"])
        if self.alibi:
            k = cfg["model.alibi_slope_max"]
            self.slopes = 2.0 ** (-np.arange(1, nh + 1) * (k / nh))
        self.attn_drop = cfg["model.attn_dropout"]
        self.head_drop = cfg["model.head_dropout"]
        self.dWq = np.zeros_like(self.Wq); self.dWk = np.zeros_like(self.Wk)
        self.dWv = np.zeros_like(self.Wv); self.dWo = np.zeros_like(self.Wo)
        self.dbq = np.zeros_like(self.bq) if self.bq is not None else None
        self.dbk = np.zeros_like(self.bk) if self.bk is not None else None
        self.dbv = np.zeros_like(self.bv) if self.bv is not None else None
        self.dbo = np.zeros_like(self.bo) if self.bo is not None else None

    def _slopes_bias(self, T, pos0, B):
        ii = np.arange(pos0, pos0 + T, dtype=np.float64)
        return (ii[:, None] - ii[None, :])[None, None] * self.slopes[:, None, None] * (-1.0)

    def __call__(self, x, pos0, cache=None, train=False, rng=None):
        B, T, d = x.shape
        nh, nkv, g, dh = self.nh, self.nkv, self.g, self.dh
        Q = x @ self.Wq + (self.bq if self.bq is not None else 0)
        K = x @ self.Wk + (self.bk if self.bk is not None else 0)
        V = x @ self.Wv + (self.bv if self.bv is not None else 0)
        Q = Q.reshape(B, T, nh, dh).transpose(0, 2, 1, 3)
        K = K.reshape(B, T, nkv, dh).transpose(0, 2, 1, 3)
        V = V.reshape(B, T, nkv, dh).transpose(0, 2, 1, 3)
        if self.qk_norm is not None:
            Q = self.qk_norm[0](Q); K = self.qk_norm[1](K)
        if self.rope is not None:
            Q = self.rope.apply(Q, pos0); K = self.rope.apply(K, pos0)
        if cache is not None:
            if cache.get("K") is not None:
                K = np.concatenate([cache["K"], K], axis=2)
                V = np.concatenate([cache["V"], V], axis=2)
            cache["K"], cache["V"] = K, V
        self._lastK, self._lastV, self._lastpos, self._lastT = K, V, pos0, T
        Krep = np.repeat(K, g, axis=1); Vrep = np.repeat(V, g, axis=1)
        S = (Q @ Krep.transpose(0, 1, 3, 2)) * self.scale
        Tt = K.shape[2]
        ii = np.arange(pos0, pos0 + T)
        jj = np.arange(Tt)
        if self.causal:
            causal = (ii[:, None] >= jj[None, :])
            if self.win:
                causal = causal & (jj[None, :] >= ii[:, None] - (self.win - 1))
            S = np.where(causal[None, None], S, self.mask_neg)
            self._causal = causal
        else:
            self._causal = None
        if self.alibi:
            S = S + self._slopes_bias(Tt, pos0, B)
        self._cap_on = self.softcap > 0
        if self._cap_on:
            self._Spre = S
            S = self.softcap * np.tanh(S / self.softcap)
        if self.chunked and T > self.chunk_size:
            cs = self.chunk_size
            P = np.empty_like(S)
            for q0 in range(0, T, cs):
                q1 = min(q0 + cs, T)
                P[..., q0:q1, :] = softmax_f(S[..., q0:q1, :], eps=self.sm_eps)
        else:
            P = softmax_f(S, eps=self.sm_eps)
        self._drop_mask = None
        if train and self.attn_drop > 0:
            keep = 1.0 - self.attn_drop
            self._drop_mask = (rng.random(P.shape) < keep) / keep
            P = P * self._drop_mask
        Y = P @ Vrep
        self._dropm2 = None
        if train and self.head_drop > 0:
            keep = 1.0 - self.head_drop
            self._dropm2 = (rng.random(Y.shape) < keep) / keep
            Y = Y * self._dropm2
        Y = Y.transpose(0, 2, 1, 3).reshape(B, T, nh * dh)
        O = Y @ self.Wo + (self.bo if self.bo is not None else 0)
        self._c = (x, Q, Krep, Vrep, P, Y)
        return O

    def back(self, dO):
        x, Q, Krep, Vrep, P, Y = self._c
        B, T, d = x.shape
        nh, nkv, g, dh = self.nh, self.nkv, self.g, self.dh
        if self.bo is not None:
            self.dbo += dO.sum(axis=(0, 1))
        dY = dO @ self.Wo.T
        self.dWo += Y.reshape(-1, nh * dh).T @ dO.reshape(-1, d)
        dY = dY.reshape(B, T, nh, dh).transpose(0, 2, 1, 3)
        if self._dropm2 is not None:
            dY = dY * self._dropm2
        dP = dY @ Vrep.transpose(0, 1, 3, 2)
        dVrep = P.transpose(0, 1, 3, 2) @ dY
        dS = softmax_b(P, dP)
        if self._cap_on:
            dS = dS * (1.0 - np.tanh(self._Spre / self.softcap) ** 2)
        dQ = dS @ Krep * self.scale
        dKrep = (dS.transpose(0, 1, 3, 2) @ Q) * self.scale
        dVrep = dVrep
        if self.qk_norm is not None:
            dQ = self.qk_norm[0].back(dQ)
            dK = dKrep.reshape(B, self.nkv, self.g, T, dh).sum(axis=2)
            dK = self.qk_norm[1].back(dK)
        else:
            dK = dKrep.reshape(B, self.nkv, self.g, T, dh).sum(axis=2)
        if self.rope is not None:
            dQ = self.rope.back(dQ, self._lastpos)
            dK = self.rope.back(dK, self._lastpos)
        dQ = dQ.transpose(0, 2, 1, 3).reshape(B, T, nh * dh)
        dK = dK.transpose(0, 2, 1, 3).reshape(B, T, nkv * dh)
        dV = dVrep.reshape(B, self.nkv, self.g, T, dh).sum(axis=2).transpose(0, 2, 1, 3).reshape(B, T, nkv * dh)
        dx = dQ @ self.Wq.T + dK @ self.Wk.T + dV @ self.Wv.T
        self.dWq += x.reshape(-1, d).T @ dQ.reshape(-1, nh * dh)
        self.dWk += x.reshape(-1, d).T @ dK.reshape(-1, nkv * dh)
        self.dWv += x.reshape(-1, d).T @ dV.reshape(-1, nkv * dh)
        if self.dbq is not None:
            self.dbq += dQ.sum(axis=(0, 1)); self.dbk += dK.sum(axis=(0, 1)); self.dbv += dV.sum(axis=(0, 1))
        return dx

    def params(self):
        ps = [("Wq", self.Wq, "attn"), ("Wk", self.Wk, "attn"), ("Wv", self.Wv, "attn"), ("Wo", self.Wo, "attn")]
        if self.bq is not None:
            ps += [("bq", self.bq, "bias"), ("bk", self.bk, "bias"), ("bv", self.bv, "bias")]
        if self.bo is not None:
            ps += [("bo", self.bo, "bias")]
        return ps
    def grads(self):
        gs = [("Wq", self.dWq), ("Wk", self.dWk), ("Wv", self.dWv), ("Wo", self.dWo)]
        if self.dbq is not None:
            gs += [("bq", self.dbq), ("bk", self.dbk), ("bv", self.dbv)]
        if self.bo is not None:
            gs += [("bo", self.dbo)]
        return gs

# ============================================================
#  FFN (dense GPT-2 / SwiGLU LLaMA)
# ============================================================
class FFN:
    def __init__(self, d, dff, cfg):
        rz = lambda *s: _init(cfg["model.init_type"], cfg["model.init_std"], s)
        zero = lambda *s: np.zeros(s) if cfg["model.bias_init_zero"] else rz(*s)
        self.gated = cfg["model.mlp_type"] == "gated"
        self.act = cfg["model.act"]
        if self.gated:
            self.Wg, self.Wu, self.W2 = rz(d, dff), rz(d, dff), rz(dff, d)
            self.bg = self.bu = self.b2 = None
            if cfg["model.mlp_bias"]:
                self.bg, self.bu, self.b2 = zero(dff), zero(dff), zero(d)
        else:
            self.W1, self.W2 = rz(d, dff), rz(dff, d)
            self.b1 = self.b2 = None
            if cfg["model.mlp_bias"]:
                self.b1, self.b2 = zero(dff), zero(d)
        self.ffn_drop = cfg["model.ffn_dropout"]
        self.mlp_clip = cfg["model.mlp_clip"]
        for nm in ("dW1", "dW2", "db1", "db2", "dWg", "dWu", "dbg", "dbu"):
            a = getattr(self, nm[1:], None)
            setattr(self, nm, np.zeros_like(a) if a is not None else None)
    def __call__(self, x, train=False, rng=None):
        self.x = x
        if self.gated:
            h1 = x @ self.Wg + (self.bg if self.bg is not None else 0)
            h2 = x @ self.Wu + (self.bu if self.bu is not None else 0)
            self.h1, self.h2, self.a = h1, h2, act_f(self.act, h1)
            h = self.a * h2
        else:
            self.h1 = x @ self.W1 + (self.b1 if self.b1 is not None else 0)
            self.a = act_f(self.act, self.h1)
            h = self.a
        self._drop = None
        if train and self.ffn_drop > 0:
            keep = 1.0 - self.ffn_drop
            self._drop = (rng.random(h.shape) < keep) / keep
            h = h * self._drop
        self._clipped = False
        if self.mlp_clip > 0:
            self._clipped = True
            self._clipmask = np.abs(h) < self.mlp_clip
            h = np.clip(h, -self.mlp_clip, self.mlp_clip)
        y = h @ self.W2 + (self.b2 if self.b2 is not None else 0)
        self.h = h
        return y
    def back(self, dy):
        dW2 = self.h.reshape(-1, self.h.shape[-1]).T @ dy.reshape(-1, dy.shape[-1])
        db2 = dy.sum(axis=(0, 1)) if self.b2 is not None else None
        dh = dy @ self.W2.T
        if self._clipped:
            dh = dh * self._clipmask
        if self._drop is not None:
            dh = dh * self._drop
        if self.gated:
            da = dh * self.h2
            dh2 = dh * self.a
            dh1 = act_b(self.act, self.h1, da)
            dx = dh1 @ self.Wg.T + dh2 @ self.Wu.T
            self.dWg += self.x.reshape(-1, self.x.shape[-1]).T @ dh1.reshape(-1, dh1.shape[-1])
            self.dWu += self.x.reshape(-1, self.x.shape[-1]).T @ dh2.reshape(-1, dh2.shape[-1])
            if self.bg is not None:
                self.dbg += dh1.sum(axis=(0, 1)); self.dbu += dh2.sum(axis=(0, 1))
            self.dW2 += dW2
            if db2 is not None:
                self.db2 += db2
            return dx
        dh1 = act_b(self.act, self.h1, dh)
        dx = dh1 @ self.W1.T
        self.dW1 += self.x.reshape(-1, self.x.shape[-1]).T @ dh1.reshape(-1, dh1.shape[-1])
        self.dW2 += dW2
        if self.b1 is not None:
            self.db1 += dh1.sum(axis=(0, 1))
        if db2 is not None:
            self.db2 += db2
        return dx
    def params(self):
        if self.gated:
            ps = [("Wg", self.Wg, "ffn"), ("Wu", self.Wu, "ffn"), ("W2", self.W2, "ffn")]
            if self.bg is not None:
                ps += [("bg", self.bg, "bias"), ("bu", self.bu, "bias"), ("b2", self.b2, "bias")]
            return ps
        ps = [("W1", self.W1, "ffn"), ("W2", self.W2, "ffn")]
        if self.b1 is not None:
            ps += [("b1", self.b1, "bias"), ("b2", self.b2, "bias")]
        return ps
    def grads(self):
        if self.gated:
            gs = [("Wg", self.dWg), ("Wu", self.dWu), ("W2", self.dW2)]
            if self.bg is not None:
                gs += [("bg", self.dbg), ("bu", self.dbu), ("b2", self.db2)]
            return gs
        gs = [("W1", self.dW1), ("W2", self.dW2)]
        if self.b1 is not None:
            gs += [("b1", self.db1), ("b2", self.db2)]
        return gs

class Block:
    def __init__(self, d, cfg, rope):
        mk = RMSNorm if cfg["model.norm_type"] == "rms" else LayerNorm
        self.n1, self.n2 = mk(d, cfg), mk(d, cfg)
        self.attn = Attention(d, cfg, rope)
        dff = int(cfg["model.d_ff"]) or int(cfg["model.d_model"] * cfg["model.ffn_mult"])
        self.ffn = FFN(d, dff, cfg)
        self.parallel = cfg["model.parallel_block"]
        self.pre = cfg["model.norm_position"] == "pre"
        self.drop = cfg["model.dropout"]
        self.resid_scale = cfg["model.resid_scale"]
        self.resid_clip = cfg["model.resid_clip"]
    def __call__(self, x, pos0, cache=None, train=False, rng=None):
        s = self.resid_scale
        if self.pre:
            if self.parallel:
                a = self.attn(self.n1(x), pos0, cache, train, rng)
                f = self.ffn(self.n2(x), train, rng)
                y = x + s * (a + f)
            else:
                x = x + s * self.attn(self.n1(x), pos0, cache, train, rng)
                x = x + s * self.ffn(self.n2(x), train, rng)
                y = x
        else:
            a = self.attn(x, pos0, cache, train, rng)
            x = self.n1(x + s * a)
            f = self.ffn(x, train, rng)
            y = self.n2(x + s * f)
        self._yclip = None
        if self.resid_clip > 0:
            self._yclip = np.abs(y) < self.resid_clip
            y = np.clip(y, -self.resid_clip, self.resid_clip)
        if train and self.drop > 0:
            keep = 1.0 - self.drop
            self._dropm = (rng.random(y.shape) < keep) / keep
            y = y * self._dropm
        return y
    def back(self, dy):
        if getattr(self, "_dropm", None) is not None:
            dy = dy * self._dropm
        if self._yclip is not None:
            dy = dy * self._yclip
        if self.pre:
            if self.parallel:
                da = dy * self.resid_scale
                df = dy * self.resid_scale
                dx = dy.copy()
                dx += self.n1.back(self.attn.back(da))
                dx += self.n2.back(self.ffn.back(df))
                return dx
            dh1 = dy.copy()
            dh1 += self.resid_scale * self.n2.back(self.ffn.back(self.resid_scale * dy))
            dx = dh1.copy()
            dx += self.resid_scale * self.n1.back(self.attn.back(self.resid_scale * dh1))
            return dx
        dh = dy * self.resid_scale
        df = self.ffn.back(self.n2.back(dh))
        da = self.attn.back(self.n1.back(dh))
        return df + da
    def params(self):
        return self.n1.params() + self.n2.params() + self.attn.params() + self.ffn.params()
    def grads(self):
        return self.n1.grads() + self.n2.grads() + self.attn.grads() + self.ffn.grads()

# ============================================================
#  MODELE COMPLET
# ============================================================
class Model:
    def __init__(self, cfg, tok):
        self.cfg = cfg
        d = int(cfg["model.d_model"])
        V = int(cfg["model.vocab_size"]) or tok.vocab_size
        self.V, self.d = V, d
        L = int(cfg["model.n_layers"])
        rz = lambda *s: _init(cfg["model.init_type"], cfg["model.init_std"], s)
        self.emb = rz(V, d)
        self.bemb = np.zeros(d) if cfg["model.emb_bias"] else None
        self.pos_type = cfg["model.pos_type"]
        self.pos_learn_scale = float(cfg["model.pos_learn_scale"])
        self.P = rz(int(cfg["model.max_seq_len"]), d) if self.pos_type == "learned" else None
        dh = int(cfg["model.dim_head"]) or d // int(cfg["model.n_heads"])
        self.rope = RoPE(dh, cfg) if self.pos_type == "rope" else None
        self.sinus = SinusPos(d, cfg) if self.pos_type == "sinus" else None
        self.out_norm_on = bool(cfg["model.out_norm"])
        self.out_scale = float(cfg["model.out_scale"])
        self.emb_norm = RMSNorm(d, cfg, eps=cfg["model.norm_eps"]) if cfg["model.emb_norm"] else None
        self.blocks = [Block(d, cfg, self.rope) for _ in range(L)]
        mk = RMSNorm if cfg["model.norm_type"] == "rms" else LayerNorm
        self.nf = mk(d, cfg)
        self.tie = cfg["model.tie_weights"]
        self.Wout = None if self.tie else rz(d, V)
        self.logit_cap = cfg["model.logit_softcap"]
        self.emb_drop = cfg["model.emb_dropout"]
        self.emb_scale = cfg["model.emb_scale"]
        self.causal = cfg["model.causal"]
        self._zero_grads()

    def _zero_grads(self):
        self._g = []
        self._p = []
        self.emb_g = np.zeros_like(self.emb)
        self._p.append(("emb", self.emb, "emb"))
        self._g.append(("emb", self.emb_g))
        if self.bemb is not None:
            self.bemb_g = np.zeros_like(self.bemb)
            self._p.append(("bemb", self.bemb, "bias")); self._g.append(("bemb", self.bemb_g))
        if self.P is not None:
            self.P_g = np.zeros_like(self.P)
            self._p.append(("pos", self.P, "emb")); self._g.append(("pos", self.P_g))
        if self.Wout is not None:
            self.Wout_g = np.zeros_like(self.Wout)
            self._p.append(("Wout", self.Wout, "out")); self._g.append(("Wout", self.Wout_g))
        for i, b in enumerate(self.blocks):
            for nm, a, k in b.params():
                self._p.append(("b%d.%s" % (i, nm), a, k))
            for nm, g in b.grads():
                self._g.append(("b%d.%s" % (i, nm), g))
        for nm, a, k in self.nf.params():
            self._p.append(("f.%s" % nm, a, k))
        for nm, g in self.nf.grads():
            self._g.append(("f.%s" % nm, g))

    def zero_grad(self):
        for nm, g in self._g:
            g[...] = 0.0

    def __call__(self, idx, pos0=0, cache=None, train=False, rng=None):
        B, T = idx.shape
        x = self.emb[idx] * self.emb_scale
        if self.emb_norm is not None:
            x = self.emb_norm(x)
        if self.bemb is not None:
            x = x + self.bemb
        if self.P is not None:
            x = x + self.P[pos0:pos0 + T][None, :, :] * self.pos_learn_scale
        if self.sinus is not None:
            x = self.sinus.add(x, pos0)
        if train and self.emb_drop > 0:
            keep = 1.0 - self.emb_drop
            self._edrop = (rng.random(x.shape) < keep) / keep
            x = x * self._edrop
        for i, b in enumerate(self.blocks):
            x = b(x, pos0, cache[i] if cache is not None else None, train, rng)
        xf = self.nf(x) if self.out_norm_on else x
        W = self.emb.T if self.tie else self.Wout
        logits = xf @ W * self.out_scale
        if self.logit_cap > 0:
            self._cap = True
            self._pre = logits
            logits = self.logit_cap * np.tanh(logits / self.logit_cap)
        self._xf, self._W = xf, W
        return logits

    def loss_and_grad(self, idx, targets, train=False, rng=None, ls=0.0, zl=0.0, scale=1.0):
        logits = self(idx, 0, None, train, rng)
        B, T, V = logits.shape
        lse = np.log(np.sum(np.exp(logits - logits.max(axis=-1, keepdims=True)), axis=-1, keepdims=True)) + logits.max(axis=-1, keepdims=True)
        logp = logits - lse
        tgt = targets.reshape(B * T)
        lp = logp.reshape(B * T, V)
        picked = lp[np.arange(B * T), tgt]
        ce = -picked.mean()
        loss = (1.0 - ls) * ce
        if ls > 0:
            loss += ls * (-lp.mean())
        if zl > 0:
            loss += zl * (lse ** 2).mean()
        loss = loss * scale
        p_all = softmax_f(logits.reshape(B * T, V))
        onehot = np.zeros_like(p_all)
        onehot[np.arange(B * T), tgt] = 1.0
        if ls > 0:
            dlogits = (1.0 - ls) * (p_all - onehot) + ls * (p_all - 1.0 / V)
        else:
            dlogits = p_all - onehot
        dlogits = dlogits * (scale / (B * T))
        if zl > 0:
            dlogits += (2.0 * zl * lse.reshape(B * T) / (B * T))[:, None] * p_all
        if self.logit_cap > 0:
            dlogits = dlogits * (1.0 - np.tanh(self._pre.reshape(B * T, V) / self.logit_cap) ** 2)
        if not self.tie:
            self.Wout_g += self._xf.reshape(-1, self.d).T @ dlogits
        else:
            self.emb_g += dlogits.T @ self._xf.reshape(-1, self.d) * self.out_scale
        dxf = dlogits.reshape(B, T, V) @ self._W.T * self.out_scale
        dxf = self.nf.back(dxf) if self.out_norm_on else dxf
        dx = dxf
        for b in reversed(self.blocks):
            dx = b.back(dx)
        if getattr(self, "_edrop", None) is not None:
            dx = dx * self._edrop
        if self.P is not None:
            self.P_g[0:dx.shape[1]] += dx.sum(axis=0) * self.pos_learn_scale
        for bt in range(B):
            np.add.at(self.emb_g, idx[bt], dx[bt])
        if self.bemb is not None:
            self.bemb_g += dx.sum(axis=(0, 1))
        return float(loss)

# ============================================================
#  OPTIMISEURS + SCHEDULER
# ============================================================
class Optim:
    def __init__(self, cfg, params):
        self.o = cfg["train.optimizer"]
        self.lr0 = cfg["train.lr"]; self.lr = self.lr0
        self.b1, self.b2 = cfg["train.beta1"], cfg["train.beta2"]
        self.eps = cfg["train.adam_eps"]
        self.wd = cfg["train.weight_decay"] if self.o in ("adamw", "lion") else 0.0
        self.wd_no_emb = cfg["train.wd_no_emb"]
        self.mom = cfg["train.momentum"]; self.nes = cfg["train.nesterov"]
        self.rho = cfg["train.rmsprop_rho"]
        self.mom_decay = cfg["train.momentum_decay"]
        self.bias_corr = cfg["train.adam_bias_correction"]
        self.lm = cfg["train.lion_lr_mult"]
        self.t = 0
        self.st = {}
        for nm, a, k in params:
            d = {}
            if self.o in ("adam", "adamw"):
                d["m"] = np.zeros_like(a); d["v"] = np.zeros_like(a)
                if cfg["train.amsgrad"]:
                    d["vmax"] = np.zeros_like(a)
            elif self.o == "lion":
                d["m"] = np.zeros_like(a)
            elif self.o in ("momentum", "rmsprop"):
                d["m"] = np.zeros_like(a)
            self.st[nm] = (a, d, k)
    def set_lr(self, lr):
        self.lr = lr
    def step(self, grads, clip=0.0, clip_val=0.0, noise=0.0, rng=None):
        self.t += 1
        gs = []
        for nm, g in grads:
            gs.append((nm, g))
        if clip_val > 0:
            for nm, g in gs:
                np.clip(g, -clip_val, clip_val, out=g)
        if clip > 0:
            tot = math.sqrt(sum(float(np.sum(g * g)) for _, g in gs))
            if tot > clip:
                s = clip / tot
                for _, g in gs:
                    g[...] = g * s
        if noise > 0 and rng is not None:
            for _, g in gs:
                g[...] = g + rng.normal(0, noise, size=g.shape)
        bc = self.bias_corr
        for nm, g in gs:
            a, d, kind = self.st[nm]
            wd = self.wd if not (self.wd_no_emb and kind in ("emb", "norm")) else 0.0
            if self.o in ("adam", "adamw"):
                m, v = d["m"], d["v"]
                m[...] = self.b1 * m + (1 - self.b1) * g
                v[...] = self.b2 * v + (1 - self.b2) * (g * g)
                mh = m / ((1 - self.b1 ** self.t) if bc else 1.0)
                vh = v / ((1 - self.b2 ** self.t) if bc else 1.0)
                if self.o == "adamw" and wd:
                    a[...] = a - wd * a
                if "vmax" in d:
                    d["vmax"][...] = np.maximum(d["vmax"], vh)
                    vh = d["vmax"]
                a[...] = a - self.lr * mh / (np.sqrt(vh) + self.eps)
            elif self.o == "lion":
                m = d["m"]
                upd = np.sign(self.b1 * m + (1 - self.b1) * g)
                m[...] = self.b2 * m + (1 - self.b2) * g
                a[...] = a - self.lr * self.lm * (upd + wd * a)
            elif self.o == "sgd":
                a[...] = a - self.lr * (g + wd * a)
            elif self.o == "momentum":
                m = d["m"]
                if self.mom_decay:
                    m[...] = m * (1 - self.mom_decay)
                if self.nes:
                    upd = self.mom * m + g
                    m[...] = upd
                    a[...] = a - self.lr * (g + self.mom * upd)
                else:
                    m[...] = self.mom * m + g
                    a[...] = a - self.lr * m
            elif self.o == "rmsprop":
                m = d["m"]
                m[...] = self.rho * m + (1 - self.rho) * (g * g)
                a[...] = a - self.lr * g / (np.sqrt(m) + 1e-8)

def sched_lr(cfg, step, total):
    lr0 = cfg["train.lr"]; w = int(cfg["train.warmup_steps"])
    if w and step < w:
        p = (step + 1) / w
        if cfg["train.warmup_type"] == "exp":
            return lr0 * (math.exp(2 * p) - 1) / (math.e ** 2 - 1)
        return lr0 * p
    p = (step - w) / max(total - w, 1)
    p = min(max(p, 0.0), 1.0)
    sch = cfg["train.scheduler"]
    mn = max(lr0 * cfg["train.lr_min_ratio"], cfg["train.lr_min_floor"])
    if sch == "constant":
        return lr0
    if sch == "cosine":
        c = cfg["train.cosine_cycles"]
        return mn + (lr0 - mn) * 0.5 * (1 + math.cos(math.pi * c * p))
    if sch == "linear":
        return lr0 + (mn - lr0) * p
    if sch == "step":
        n = step // max(int(cfg["train.step_every"]), 1)
        return max(lr0 * (cfg["train.step_gamma"] ** n), mn)
    if sch == "exp":
        return max(lr0 * math.exp(-cfg["train.exp_k"] * step), mn)
    return lr0

# ============================================================
#  DONNEES : fenetres
# ============================================================
class Data:
    def __init__(self, cfg, tok):
        text = load_corpus_text(cfg)
        add_bos = cfg["data.add_bos"]; add_eos = cfg["data.add_eos"]
        lines = text.split(cfg["data.sep_token"] or "\n")
        parts = []
        for l in lines:
            if l:
                parts.append(tok.encode(l, add_bos, add_eos))
        ids = np.concatenate(parts) if parts else np.array([tok.bos_id], dtype=np.int64)
        n = len(ids)
        cut = int(n * cfg["data.train_ratio"]) if cfg["data.eval_holdout_last"] else int(n * cfg["data.train_ratio"])
        self.train_ids, self.val_ids = ids[:cut], ids[cut:n]
        if len(self.val_ids) < 8:
            self.val_ids = self.train_ids[-min(len(self.train_ids), 256):]
        self.cache = {} if cfg["data.cache_tokens"] else None
    def windows(self, ids, B, T, rng, jitter=0, shuffle=True, seq_len_override=None):
        T = int(seq_len_override or T)
        n = len(ids)
        while n < T + 2:
            ids = np.concatenate([ids, ids])
            n = len(ids)
        starts = np.arange(0, n - T - 1, max(int(T * 0.5), 1))
        if shuffle:
            starts = starts.copy()
            rng.shuffle(starts)
        if jitter:
            starts = np.clip(starts + rng.randint(-jitter, jitter + 1, size=len(starts)), 0, n - T - 1)
        xs, ys = [], []
        for s in starts[:B]:
            seg = ids[s: s + T + 1]
            xs.append(seg[:-1]); ys.append(seg[1:])
        if len(xs) < B:
            for s in starts[: B - len(xs)]:
                seg = ids[s: s + T + 1]
                xs.append(seg[:-1]); ys.append(seg[1:])
        return np.stack(xs), np.stack(ys)

# ============================================================
#  ENTRAINEMENT
# ============================================================
def evaluate(model, data, cfg, tok, rng, steps=None):
    B, T = int(cfg["train.batch_size"]), int(cfg["train.seq_len"])
    n = int(steps or cfg["bench.eval_steps"])
    tot, cnt = 0.0, 0
    hit = 0; cntk = 0
    for _ in range(n):
        x, y = data.windows(data.val_ids, B, T, rng, shuffle=False)
        logits = model(x, 0, None, False, None)
        lse = np.log(np.sum(np.exp(logits - logits.max(axis=-1, keepdims=True)), axis=-1, keepdims=True)) + logits.max(axis=-1, keepdims=True)
        logp = logits - lse
        tgt = y.reshape(-1)
        lp = logp.reshape(-1, model.V)
        tot += float(-lp[np.arange(len(tgt)), tgt].mean()); cnt += 1
        k = max(int(cfg["bench.topk_probe"]), 1)
        top = np.argpartition(lp, -k, axis=-1)[:, -k:]
        hit += int((top == tgt[:, None]).any(axis=1).sum()); cntk += len(tgt)
    loss = tot / max(cnt, 1)
    return {"loss": loss, "ppl": math.exp(min(loss, 20.0)), "topk": hit / max(cntk, 1)}

def baseline_ppl(data, tok, cfg, which="all"):
    ids = data.val_ids
    seed = int(cfg.get("bench.baseline_seed", 0))
    if seed and len(ids) > 5000:
        rng0 = np.random.RandomState(seed)
        idx = rng0.choice(len(ids), size=5000, replace=False)
        ids = ids[np.sort(idx)]
    rng = np.random.RandomState(0)
    out = {}
    V = tok.vocab_size
    if which in ("all", "random"):
        out["random"] = math.log(V)
    if which in ("all", "unigram"):
        counts = np.bincount(ids, minlength=V).astype(np.float64) + 1e-9
        p = counts / counts.sum()
        out["unigram"] = float(-(p * np.log(p)).sum())
    if which in ("all", "bigram"):
        M = np.ones((V, V)) * 1e-6
        a, b = ids[:-1], ids[1:]
        np.add.at(M, (a, b), 1.0)
        M = M / M.sum(axis=1, keepdims=True)
        ll = np.log(M[a, b])
        out["bigram"] = float(-ll.mean())
    return out

def save_ckpt(model, opt, cfg, tok, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    pd = {"p_" + nm: a for nm, a, k in model._p}
    if opt is not None and cfg["train.save_optimizer"]:
        for nm, (a, d, k) in opt.st.items():
            for kk, arr in d.items():
                pd["o_%s__%s" % (nm, kk)] = arr
    pd["_meta_json"] = np.array(json.dumps({"cfg": cfg, "version": VERSION}))
    np.savez_compressed(path, **pd)
    return path

def load_ckpt(model, opt, path):
    z = np.load(path, allow_pickle=False)
    for nm, a, k in model._p:
        key = "p_" + nm
        if key in z:
            a[...] = z[key]
    if opt is not None:
        for nm, (a, d, k) in opt.st.items():
            for kk in list(d.keys()):
                key = "o_%s__%s" % (nm, kk)
                if key in z:
                    d[kk][...] = z[key]
    return True

def train_model(cfg, tok, data, log=print, stop_flag=None, live_chart=None):
    rng = np.random.RandomState(int(cfg["train.seed"]))
    model = Model(cfg, tok)
    nparams = sum(a.size for _, a, k in model._p)
    log("archi", "ok", "modele : %d params, vocab %d, %d couches, d_model %d, têtes %d/%d" %
        (nparams, model.V, len(model.blocks), cfg["model.d_model"], cfg["model.n_heads"], cfg["model.n_kv_heads"]))
    opt = Optim(cfg, model._p)
    total = int(cfg["train.steps"])
    B = int(cfg["train.batch_size"])
    accum = int(cfg["train.grad_accum"])
    lscale = float(cfg["train.loss_scale"])
    growth = int(cfg["train.batch_growth_steps"])
    csv_rows = []
    curve = []
    best = 1e9; best_step = -1; bad = 0
    t0 = time.time()
    ckpt_dir = os.path.expanduser(cfg["ckpt.dir"])
    os.makedirs(ckpt_dir, exist_ok=True)
    if cfg["train.eval_first"]:
        ev0 = evaluate(model, data, cfg, tok, rng, steps=min(int(cfg["train.eval_steps"]), 10))
        log("eval", "info", "avant entraînement : val loss %.4f  ppl %.2f" % (ev0["loss"], ev0["ppl"]))
    for step in range(total):
        if stop_flag is not None and stop_flag():
            log("hub", "warn", "arret demande au pas %d" % step)
            break
        seq = int(cfg["train.seq_len"])
        if cfg["train.curriculum"]:
            cs = int(cfg["train.curriculum_start"])
            seq = int(cs + (cfg["train.seq_len"] - cs) * step / max(total - 1, 1))
        opt.set_lr(sched_lr(cfg, step, total))
        Beff = B * (1 + step // growth) if growth else B
        loss_acc = 0.0
        ok = True
        for _m in range(accum):
            x, y = data.windows(data.train_ids, Beff, seq, rng, jitter=int(cfg["train.window_jitter"]),
                                shuffle=cfg["train.shuffle"])
            model.zero_grad()
            L = model.loss_and_grad(x, y, train=True, rng=rng,
                                    ls=cfg["train.label_smoothing"], zl=cfg["train.z_loss"],
                                    scale=lscale)
            if not math.isfinite(L):
                ok = False
                break
            loss_acc += L / accum
        if not ok:
            log("train", "err", "perte non finie au pas %d — pas saute" % step)
            continue
        opt.step(model._g, clip=cfg["train.grad_clip"], clip_val=cfg["train.clip_by_value"],
                 noise=cfg["train.grad_noise"], rng=rng)
        curve.append(loss_acc / max(lscale, 1e-9))
        csv_rows.append((step, loss_acc / max(lscale, 1e-9), opt.lr))
        if cfg["train.ema_decay"] > 0 and step >= int(cfg["train.ema_start"]):
            if not hasattr(model, "_ema"):
                model._ema = [(nm, a.copy()) for nm, a, k in model._p]
            dcy = cfg["train.ema_decay"]
            for (nm, e), (_, a, _k) in zip(model._ema, model._p):
                e[...] = dcy * e + (1 - dcy) * a
        if step % max(int(cfg["train.log_every"]), 1) == 0 or step == total - 1:
            el = time.time() - t0
            sps = (step + 1) / max(el, 1e-9)
            lrs = ("  lr %.5f" % opt.lr) if cfg["train.log_lr"] else ""
            log("train", "info", "pas %d/%d  loss %.4f%s  %.1f pas/s" % (step + 1, total, loss_acc, lrs, sps))
            if live_chart:
                live_chart(curve)
        if cfg["train.eval_every"] and (step + 1) % int(cfg["train.eval_every"]) == 0:
            ev = evaluate(model, data, cfg, tok, rng, steps=int(cfg["train.eval_steps"]))
            log("eval", "ok", "pas %d : val loss %.4f  ppl %.2f  top-%d %.1f%%" %
                (step + 1, ev["loss"], ev["ppl"], int(cfg["bench.topk_probe"]), 100 * ev["topk"]))
            if cfg["train.early_stop_loss"] and ev["loss"] < cfg["train.early_stop_loss"]:
                log("train", "ok", "seuil atteint — arret anticipé")
                break
            if ev["loss"] < best:
                best, best_step, bad = ev["loss"], step, 0
                if cfg["train.restore_best"]:
                    save_ckpt(model, None, cfg, tok, os.path.join(ckpt_dir, cfg["train.best_ckpt_file"]))
            else:
                bad += 1
                if bad >= int(cfg["train.early_stop_patience"]) and cfg["train.early_stop_patience"] > 0:
                    log("train", "warn", "early stopping (%d evals sans progrès)" % bad)
                    break
        if cfg["train.time_limit_s"] and time.time() - t0 > cfg["train.time_limit_s"]:
            log("train", "warn", "limite de temps atteinte")
            break
        if cfg["train.checkpoint_every"] and (step + 1) % int(cfg["train.checkpoint_every"]) == 0:
            name = cfg["ckpt.prefix"]
            if cfg["ckpt.timestamped"]:
                name += "-" + time.strftime("%Y%m%d-%H%M%S")
            p = save_ckpt(model, opt if cfg["train.save_optimizer"] else None, cfg, tok,
                          os.path.join(ckpt_dir, "%s-%06d.npz" % (name, step + 1)))
            log("ckpt", "info", "checkpoint : " + p)
            _prune_ckpt(ckpt_dir, int(cfg["ckpt.keep_last"]), prefix=cfg["ckpt.prefix"])
    if cfg["train.restore_best"] and best_step >= 0:
        p = os.path.join(ckpt_dir, cfg["train.best_ckpt_file"])
        if os.path.exists(p):
            load_ckpt(model, None, p)
            log("train", "ok", "meilleur modèle restauré (pas %d, loss %.4f)" % (best_step + 1, best))
    if cfg["train.log_to_csv"]:
        p = os.path.expanduser(cfg["train.log_csv_file"])
        with open(p, "w") as f:
            f.write("step,loss,lr\n")
            for r in csv_rows:
                f.write("%d,%.6f,%.8f\n" % r)
        log("report", "info", "courbe écrite : " + p)
    if cfg["bench.gen_check"]:
        try:
            gcfg = dict(cfg)
            gcfg["gen.temperature"] = cfg["bench.gen_temp"]
            gcfg["gen.max_new_tokens"] = cfg["bench.gen_tokens"]
            gcfg["gen.echo_prompt"] = False
            sample = generate_text(model, tok, gcfg, "", log=log)
            log("bench", "ok", "échantillon de contrôle : « %s »" % sample[0][:100])
        except Exception as e:
            log("bench", "warn", "échantillon impossible : %s" % e)
    if cfg["report.on_train_end"] and cfg["report.save_loss_curve"]:
        _write_report(cfg, csv_rows, nparams)
    return {"model": model, "curve": curve, "nparams": nparams, "best": best}

def _prune_ckpt(d, keep, prefix="ckpt"):
    fs = sorted(f for f in os.listdir(d) if f.startswith(prefix) and f.endswith(".npz"))
    for f in fs[:-keep]:
        try:
            os.remove(os.path.join(d, f))
        except Exception:
            pass

def _write_report(cfg, rows, nparams):
    d = os.path.expanduser(cfg["report.dir"])
    os.makedirs(d, exist_ok=True)
    fmt = cfg["report.format"]
    dec = int(cfg["report.decimals"])
    sep = "," if fmt == "csv" else "\t" if fmt == "tsv" else None
    lines = []
    if fmt == "md":
        lines.append("# Nercel Forge — courbe d'entraînement")
        lines.append("")
        lines.append("| pas | perte | lr |")
        lines.append("|---|---|---|")
        for s, l, r in rows:
            lines.append("| %d | %.*f | %.*f |" % (s, dec, l, dec, r))
    elif fmt == "txt":
        for s, l, r in rows:
            lines.append("pas %d  perte %.*f  lr %.*f" % (s, dec, l, dec, r))
    else:
        lines.append("step%sperte%sr" % (sep, sep))
        for s, l, r in rows:
            lines.append(("%d%s%.*f%s%.*f" % (s, sep, dec, l, sep, dec, r)))
    if cfg["report.include_config"]:
        lines.append("")
        lines.append(json.dumps({k: v for k, v in cfg.items() if k.startswith(("model.", "train."))}, indent=0, default=str))
    if cfg["report.include_timing"]:
        lines.append("")
        lines.append("params : %d — généré par Nercel Forge %s" % (nparams, VERSION))
    p = os.path.join(d, cfg["report.file"] + ("-" + time.strftime("%Y%m%d-%H%M%S") if cfg["report.timestamp"] else "") + "." + fmt)
    mode = "a" if cfg["report.append_mode"] else "w"
    with open(p, mode) as f:
        f.write("\n".join(lines) + "\n")
    return p

# ============================================================
#  GENERATION (sampling complet + beam + KV cache)
# ============================================================
def apply_penalties(logits, ctx_ids, cfg):
    lp = logits.copy()
    rp = cfg["gen.repetition_penalty"]
    if rp > 1.0 and len(ctx_ids):
        for t in set(ctx_ids[-128:]):
            lp[t] = lp[t] / rp if lp[t] > 0 else lp[t] * rp
    fp, pp = cfg["gen.frequency_penalty"], cfg["gen.presence_penalty"]
    if fp or pp:
        counts = np.bincount(np.array(ctx_ids[-512:]), minlength=len(lp)).astype(np.float64)
        lp = lp - fp * counts - pp * (counts > 0)
    if cfg["gen.eos_bias"]:
        lp[int(cfg["model.eos_id"])] += cfg["gen.eos_bias"]
    if not cfg["gen.allow_unk"]:
        lp[int(cfg["model.unk_id"])] = -1e10
    if cfg["gen.ban_bos"]:
        lp[int(cfg["model.bos_id"])] = -1e10
    return lp

def _ban_ngram(lp, ctx, n):
    if n <= 0 or len(ctx) < n - 1:
        return lp
    pref = tuple(ctx[-(n - 1):]) if n > 1 else ()
    for i in range(len(ctx) - n + 1):
        if tuple(ctx[i:i + n - 1]) == pref:
            lp[ctx[i + n - 1]] = -1e10
    return lp

def _keep_mask(lp, order, cum, p):
    k = max(1, int(np.searchsorted(cum, p)) + 1)
    mask = np.full(len(lp), -1e10)
    mask[order[:k]] = lp[order[:k]]
    return mask

def sample_token(logits, cfg, rng, ctx):
    lp = apply_penalties(logits, ctx, cfg)
    n = int(cfg["gen.no_repeat_ngram"])
    lp = _ban_ngram(lp, ctx, n)
    if cfg["gen.dither"] > 0:
        lp = lp + rng.uniform(-cfg["gen.dither"], cfg["gen.dither"], size=lp.shape)
    if cfg["gen.greedy"]:
        return int(np.argmax(lp))
    if not cfg["gen.temperature_last"]:
        lp = lp / max(cfg["gen.temperature"], 1e-4)
    if cfg["gen.top_k"] > 0:
        kth = np.partition(lp, -int(cfg["gen.top_k"]))[-int(cfg["gen.top_k"])]
        lp = np.where(lp < kth, -1e10, lp)
    if cfg["gen.top_p"] < 1.0:
        pr = softmax_f(lp)
        order = np.argsort(-pr)
        _lp = _keep_mask(lp, order, np.cumsum(pr[order]), cfg["gen.top_p"])
        lp = _lp
    if cfg["gen.min_p"] > 0:
        pr = softmax_f(lp)
        thr = pr.max() * cfg["gen.min_p"]
        lp = np.where(pr < thr, -1e10, lp)
    if cfg["gen.top_a"] > 0:
        pr = softmax_f(lp)
        thr = (pr.max() ** 2) * cfg["gen.top_a"]
        lp = np.where(pr < thr, -1e10, lp)
    if cfg["gen.typical_p"] < 1.0:
        pr = softmax_f(lp)
        ent = -(pr * np.log(pr + 1e-9)).sum()
        dev = -np.log(pr + 1e-9) - ent
        order = np.argsort(dev)
        lp = _keep_mask(lp, order, np.cumsum(pr[order]), cfg["gen.typical_p"])
    if cfg["gen.temperature_last"]:
        lp = lp / max(cfg["gen.temperature"], 1e-4)
    pr = softmax_f(lp)
    return int(rng.choice(len(pr), p=pr))

def generate_text(model, tok, cfg, prompt, log=print):
    rng = np.random.RandomState(int(cfg["gen.gen_seed"]))
    ids = tok.encode(cfg["gen.prefix"] + prompt, add_bos=True).tolist()
    ids = ids[-int(cfg["gen.max_prompt_tokens"]):]
    stop = [s for s in (cfg["gen.stop_strings"] or "").split("|") if s]
    use_cache = bool(cfg["model.kv_cache"])
    outs = []
    for si in range(int(cfg["gen.n_samples"])):
        ctx = list(ids)
        cache = [{"K": None, "V": None} for _ in model.blocks] if use_cache else None
        logits = model(np.array([ctx], dtype=np.int64), 0, cache, False, None)
        if cfg["gen.show_top_probs"] > 0:
            pr = softmax_f(logits[0, -1])
            top = np.argsort(-pr)[: int(cfg["gen.show_top_probs"])]
            log("gen", "info", "top-%d : %s" % (cfg["gen.show_top_probs"],
                ", ".join("%r %.2f" % (tok.itos[t], pr[t]) for t in top)))
        nxt = sample_token(logits[0, -1], cfg, rng, ctx)
        ctx.append(nxt); gen = [nxt]
        for i in range(1, int(cfg["gen.max_new_tokens"])):
            lx = np.array([[ctx[-1]]], dtype=np.int64)
            if use_cache:
                logits = model(lx, len(ctx) - 1, cache, False, None)
            else:
                logits = model(np.array([ctx], dtype=np.int64), 0, None, False, None)
            t = sample_token(logits[0, -1], cfg, rng, ctx)
            if t == tok.eos_id and cfg["gen.stop_on_eos"] and (i + 1) >= int(cfg["gen.min_new_tokens"]):
                break
            ctx.append(t); gen.append(t)
            txt = tok.decode(gen)
            if stop and any(s in txt for s in stop):
                break
        out = tok.decode(gen)
        if cfg["gen.strip_trailing_ws"]:
            out = out.rstrip()
        if cfg["gen.echo_prompt"]:
            out = (cfg["gen.prefix"] + prompt) + out
        outs.append(out)
    return outs

def generate_beam(model, tok, cfg, prompt, log=print):
    rng = np.random.RandomState(int(cfg["gen.gen_seed"]))
    b = max(int(cfg["gen.beam"]), 1)
    ids = tok.encode(cfg["gen.prefix"] + prompt, add_bos=True).tolist()
    beams = [(0.0, ids)]
    for _ in range(int(cfg["gen.max_new_tokens"])):
        cand = []
        for sc, ctx in beams:
            logits = model(np.array([ctx], dtype=np.int64), 0, None, False, None)[0, -1]
            lp = _ban_ngram(apply_penalties(logits, ctx, cfg), ctx, int(cfg["gen.no_repeat_ngram"]))
            logp = lp - (np.log(np.sum(np.exp(lp - lp.max()))) + lp.max())
            top = np.argsort(-logp)[: b]
            for t in top:
                cand.append((sc + float(logp[t]), ctx + [int(t)]))
        cand.sort(key=lambda x: -x[0] / (len(x[1]) ** cfg["gen.length_penalty"]))
        beams = cand[: b]
        if all(ctx[-1] == tok.eos_id for _, ctx in beams):
            break
    sc, ctx = beams[0]
    out = tok.decode(ctx[len(ids):])
    if cfg["gen.echo_prompt"]:
        out = (cfg["gen.prefix"] + prompt) + out
    return [out]

# ============================================================
#  USINE AGENTIQUE
# ============================================================
def run_factory(cfg, log=print, stop_flag=None, live_chart=None):
    roles = [r.strip() for r in (cfg["agent.roles"] or "").split(",") if r.strip()]
    t_factory = time.time()
    details = bool(cfg["agent.report_role_details"])
    every = max(int(cfg["agent.chart_every"]), 1)
    chart_i = [0]
    def L(agent, level, text):
        if not details and level == "info" and agent in ("train", "eval", "ckpt"):
            return
        log(agent, level, text)
    def LC(curve):
        chart_i[0] += 1
        if chart_i[0] % every == 0 and live_chart:
            live_chart(curve)
    log("usine", "ok", "usine lancée : %d agents (%s)" % (len(roles[:int(cfg["agent.count"])]), ", ".join(roles[:int(cfg["agent.count"])])))
    results = {}
    steps_cap = min(int(cfg["train.steps"]), int(cfg["agent.train_steps_cap"]))
    for i, role in enumerate(roles[: int(cfg["agent.count"])]):
        if stop_flag is not None and stop_flag():
            log("usine", "warn", "arrêt demandé — étape %s sautée" % role)
            break
        if cfg["agent.notify_status"]:
            log("usine", "info", "étape %d/%d : agent « %s » démarre" % (i + 1, len(roles), role))
        t0 = time.time()
        attempt = 0
        while True:
            try:
                if role == "tokeniseur":
                    text = load_corpus_text(cfg)
                    tok = Tok(cfg, text)
                    data = Data(cfg, tok)
                    log(role, "ok", "corpus %d chars, vocab %d (%s), train %d / val %d tokens" %
                        (len(text), tok.vocab_size, cfg["data.tokenizer"], len(data.train_ids), len(data.val_ids)))
                    results["tok"], results["data"] = tok, data
                elif role == "architecte":
                    if "tok" not in results:
                        raise RuntimeError("le tokeniseur doit passer avant l'architecte")
                    m = Model(cfg, results["tok"])
                    np_ = sum(a.size for _, a, k in m._p)
                    log(role, "ok", "modèle construit : %d params (%d couches, d=%d, FFN %s, positions %s)" %
                        (np_, len(m.blocks), cfg["model.d_model"], cfg["model.mlp_type"], cfg["model.pos_type"]))
                    results["model"] = m
                elif role == "entraineur":
                    if cfg["agent.auto_train"]:
                        if "tok" not in results:
                            raise RuntimeError("données absentes")
                        sub = dict(cfg); sub["train.steps"] = steps_cap
                        r = train_model(sub, results["tok"], results["data"], log=log, stop_flag=stop_flag, live_chart=LC)
                        results["model"], results["curve"], results["nparams"] = r["model"], r["curve"], r["nparams"]
                    else:
                        log(role, "info", "auto_train désactivé — étape ignorée")
                elif role == "evaluateur":
                    if cfg["agent.auto_eval"] and "model" in results:
                        ev = evaluate(results["model"], results["data"], cfg, results["tok"], np.random.RandomState(0))
                        metric = ev["ppl"] if cfg["agent.eval_metric"] == "ppl" else ev["loss"]
                        log(role, "ok", "métrique (%s) = %.4f  (loss %.4f, ppl %.2f, top-%d %.1f%%)" %
                            (cfg["agent.eval_metric"], metric, ev["loss"], ev["ppl"], int(cfg["bench.topk_probe"]), 100 * ev["topk"]))
                        if cfg["agent.baseline_compare"]:
                            bl = baseline_ppl(results["data"], results["tok"], cfg, cfg["bench.baselines"])
                            for k, v in bl.items():
                                log(role, "info", "baseline %s : ppl %.2f — le modèle fait mieux : %s" %
                                    (k, math.exp(v), "OUI" if ev["loss"] < v else "non"))
                    else:
                        log(role, "info", "auto_eval désactivé — étape ignorée")
                elif role == "generateur":
                    p = "le modele"
                    outs = generate_beam(results["model"], results["tok"], cfg, p) if int(cfg["gen.beam"]) > 1 \
                        else generate_text(results["model"], results["tok"], cfg, p)
                    log(role, "ok", "échantillon : « %s »" % outs[0][:90])
                    results["sample"] = outs[0]
                elif role == "exporteur":
                    if cfg["agent.auto_export"] and "model" in results:
                        d = os.path.expanduser(cfg["ckpt.dir"])
                        os.makedirs(d, exist_ok=True)
                        p = save_ckpt(results["model"], None, cfg, results["tok"], os.path.join(d, "factory.npz"))
                        log(role, "ok", "checkpoint exporté : " + p)
                        if cfg["ckpt.export_config_json"]:
                            cj = os.path.join(d, "config.json")
                            with open(cj, "w") as f:
                                json.dump(cfg, f, indent=int(cfg["vs.preset_indent"]), default=str)
                            log(role, "info", "config : " + cj)
                    else:
                        log(role, "info", "auto_export désactivé — étape ignorée")
                else:
                    log(role, "warn", "rôle inconnu — ignoré")
                if cfg["agent.verify_outputs"]:
                    if role == "tokeniseur" and results.get("tok") is not None and results["tok"].vocab_size < 8:
                        raise RuntimeError("vocab trop petit — données suspectes")
                    if role == "architecte" and "model" in results:
                        for nm, a, _k in results["model"]._p:
                            if not np.all(np.isfinite(a)):
                                raise RuntimeError("poids non finis dans %s" % nm)
                    if role == "entraineur" and results.get("curve"):
                        if not np.all(np.isfinite(results["curve"])):
                            raise RuntimeError("courbe de perte non finie")
                    if role == "generateur" and not results.get("sample"):
                        raise RuntimeError("échantillon vide")
                break
            except Exception as e:
                attempt += 1
                if attempt <= int(cfg["agent.retries"]):
                    wait = 0.2 * (cfg["agent.retry_backoff"] ** attempt)
                    log(role, "warn", "essai %d échoué (%s) — nouvel essai dans %.1fs" % (attempt, e, wait))
                    time.sleep(wait)
                else:
                    log(role, "err", "échec définitif : %s" % e)
                    if cfg["agent.stop_on_error"]:
                        return results
                    break
        ff = int(cfg["agent.fail_fast_steps"])
        if ff and role == "entraineur" and results.get("curve") and len(results["curve"]) >= ff:
            c = results["curve"]
            if c[-1] > c[0] * 0.95:
                log("usine", "warn", "fail-fast : pas de progrès après %d pas — arrêt de l'usine" % ff)
                return results
        if cfg["agent.pause_between_ms"]:
            time.sleep(cfg["agent.pause_between_ms"] / 1000.0)
    if cfg["agent.promote_best"] and "curve" in results and results["curve"]:
        log("usine", "ok", "meilleure perte observée : %.4f" % min(results["curve"]))
    log("usine", "ok", "usine terminée en %.1fs" % (time.time() - t_factory))
    return results

# ============================================================
#  CLI (utilisé par l'extension VS Code)
# ============================================================
def _load_preset(path):
    p = os.path.expanduser(path)
    with open(p) as f:
        return json.load(f)

def cli():
    ap = argparse.ArgumentParser(prog="forge.py", description="Nercel Forge %s — moteur Transformer" % VERSION)
    ap.add_argument("cmd", choices=["train", "generate", "benchmark", "options", "factory", "info"])
    ap.add_argument("--preset", default=None)
    ap.add_argument("--prompt", default="le modele")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--section", default=None)
    a = ap.parse_args()
    cfg = build_cfg(_load_preset(a.preset) if a.preset else None)
    if a.cmd == "info":
        print("Nercel Forge %s — %d options registrees" % (VERSION, options_count()))
        for s in SECTIONS:
            n = sum(1 for k, *_ in OPTIONS if k.startswith(s + "."))
            print("  %-8s %3d options" % (s, n))
        return
    if a.cmd == "options":
        for k, t, d, s, h in OPTIONS:
            if a.section and not k.startswith(a.section + "."):
                continue
            print("%-36s %-6s defaut=%-10s %s" % (k, t, d, h))
        return
    text = load_corpus_text(cfg)
    tok = Tok(cfg, text)
    data = Data(cfg, tok)
    if a.cmd == "train":
        if a.steps:
            cfg["train.steps"] = a.steps
        r = train_model(cfg, tok, data)
        print("termine : perte finale %.4f, %d params" % (r["curve"][-1] if r["curve"] else -1, r["nparams"]))
    elif a.cmd == "factory":
        run_factory(cfg)
    elif a.cmd == "benchmark":
        r = train_model(cfg, tok, data)
        ev = evaluate(r["model"], data, cfg, tok, np.random.RandomState(0))
        print("val loss %.4f  ppl %.2f" % (ev["loss"], ev["ppl"]))
        for k, v in baseline_ppl(data, tok, cfg, cfg["bench.baselines"]).items():
            print("baseline %-8s ppl %.2f" % (k, math.exp(v)))
    elif a.cmd == "generate":
        model = Model(cfg, tok)
        if a.checkpoint:
            load_ckpt(model, None, os.path.expanduser(a.checkpoint))
            print("[checkpoint charge : %s]" % a.checkpoint)
        else:
            print("[modele non entraîne — generation aleatoire ; lance d'abord: forge.py train]")
        outs = generate_beam(model, tok, cfg, a.prompt) if int(cfg["gen.beam"]) > 1 \
            else generate_text(model, tok, cfg, a.prompt)
        for o in outs:
            print(o)

if __name__ == "__main__":
    cli()
