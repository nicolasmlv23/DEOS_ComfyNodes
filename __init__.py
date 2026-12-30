"""ComfyUI-DEOS: character nodes for the DEOS game pipeline (DEOS_Concept, DEOS_3D).

Everything runs inside ComfyUI (local PC or RunComfy). The texts (LLM rules, banned words, concept prompt) and the keyword
lists live next to this file, so they can be edited without touching the code; the workflows get them as node widgets."""
from __future__ import annotations

import json
import os
import random
import re
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _install_assets() -> None:
    """The pack's assets/ (sheet templates, base rig, example concept) are copied into ComfyUI's input folder once, so the
    workflows' LoadImage nodes find them on a fresh machine (RunComfy). A file already there is never overwritten."""
    try:
        import shutil
        import folder_paths
        dst = Path(folder_paths.get_input_directory())
        for f in (HERE / "assets").glob("*"):
            if f.is_file() and not (dst / f.name).exists():
                dst.mkdir(parents=True, exist_ok=True)
                shutil.copy2(f, dst / f.name)
                print(f"[DEOS] copied {f.name} to the input folder", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"[DEOS] assets not copied: {e}", flush=True)


_install_assets()
CATS = ("race", "ethnicity", "class", "clothing", "features", "hair_color", "hair_detail", "topper")
LABEL = {"race": "Race", "ethnicity": "Ethnicity", "class": "Class", "clothing": "Clothing", "features": "Features",
         "hair_color": "HairColor", "hair_detail": "HairDetail", "topper": "Topper"}
NONE, RANDOM = "(none)", "random"


def _read(name: str) -> str:
    try:
        return (HERE / name).read_text(encoding="utf-8")
    except OSError:
        return ""


def _lists() -> dict:
    try:
        d = json.loads(_read("categories.json") or "{}")
    except ValueError:
        d = {}
    return {c: [str(x) for x in d.get(c, [])] for c in CATS}


def banned_of(text: str) -> list[str]:
    """The banned words / phrases (one per line, # = comment), lower case."""
    out = []
    for ln in (text or "").splitlines():
        ln = ln.strip().lower()
        if ln and not ln.startswith("#"):
            out.append(ln)
    return out


def hits(text: str, banned: list[str]) -> list[str]:
    t = (text or "").lower()
    return [b for b in banned if re.search(r"(?<![a-záéíóúñ])" + re.escape(b) + r"(?![a-záéíóúñ])", t)]


def _strip_tail(t: str) -> str:
    """The game body has no tail: drop every mention of one ("stripes along the legs and tail base"), keep "No tail"."""
    t = re.sub(r"\s*(?:,|;|\band\b)\s*(?:the\s+|a\s+|his\s+|her\s+|its\s+)?(?:[a-z-]+\s+){0,2}tails?(?:\s+(?:base|tip|stripes|rings|fur))?\b(?!\s+(?:is|are)\b)", "", t, flags=re.I)
    sents = re.split(r"(?<=[.!?])\s+", t)
    ok = lambda x: not re.search(r"\btails?\b", x, re.I) or re.search(r"\b(?:no|without)\s+(?:a\s+)?tails?\b", x, re.I)
    return " ".join(x for x in sents if x and ok(x)).strip()


def clean_answer(text: str, banned: list[str], limit: int = 1400) -> str:
    """The LLM answer -> one clean paragraph: no reasoning block, no title, no quotes / markdown, no sentence with a banned word."""
    t = re.sub(r"<think>.*?</think>", " ", str(text or ""), flags=re.S | re.I)
    t = re.sub(r"^.*?</think>", " ", t, flags=re.S | re.I)          # an answer whose opening tag was cut
    t = re.sub(r"(?im)^\s*(\*\*)?character description(\*\*)?\s*:?\s*", "", t)
    t = re.sub(r"[*_#`>]+", "", t).replace("“", "").replace("”", "").replace('"', "")
    t = re.sub(r"\s+", " ", t).strip()
    sents = re.split(r"(?<=[.!?])\s+", t)
    keep = [s for s in sents if s and not hits(s, banned)]
    t = " ".join(keep).strip()
    t = _strip_tail(t)
    if t and not re.search(r"\bno tail\b", t, re.I):
        t += " No tail."
    if len(t) > limit:
        cut = t[:limit]
        t = cut[: cut.rfind(".") + 1] if "." in cut else cut
    return t


# ---------------------------------------------------------------- nodes

class DEOSText:
    """A block of text (LLM rules, banned words, the concept prompt). Filled from the pack's .txt when empty."""
    FILES = {"rules": "rules_character_description.txt", "banned words": "banned_words.txt", "concept prompt": "concept_prompt_template.txt",
             "sheet prompt": "sheet_prompt_template.txt", "qa prompt": "qa_prompt.txt", "compare prompt": "compare_prompt.txt"}

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"kind": (list(cls.FILES) + ["custom"], {"default": "rules"}),
                             "text": ("STRING", {"multiline": True, "default": ""})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, kind, text):
        t = text if text.strip() else _read(self.FILES.get(kind, ""))
        return (t,)


EYE_COLOURS = ["emerald green", "sky blue", "deep blue", "violet", "warm hazel", "chocolate brown", "teal",
               "honey gold", "grey-blue", "leaf green", "turquoise", "lilac", "dark brown", "ice blue", "olive green"]
HARMONIES = ["triadic", "complementary", "split-complementary", "analogous"]


class DEOSCharacterKeywords:
    """The game's keyword table: one pick per category, "random" for testing combinations, "(none)" to leave it out.
    Any string is accepted (the game sends its own values); a keyword with a banned word is dropped."""

    @classmethod
    def INPUT_TYPES(cls):
        L = _lists()
        req = {c: ([NONE, RANDOM] + L[c], {"default": RANDOM}) for c in CATS}
        req["extra"] = ("STRING", {"default": "", "tooltip": "Optional free keywords, comma separated (the game's optional ones)"})
        req["seed"] = ("INT", {"default": 0, "min": 0, "max": 2**31 - 1, "control_after_generate": True, "tooltip": "Seed of the random picks"})
        return {"required": req, "optional": {"rules": ("STRING", {"forceInput": True}), "banned": ("STRING", {"forceInput": True})}}

    @classmethod
    def VALIDATE_INPUTS(cls, **kw):
        return True   # the game may send values that are not in categories.json

    RETURN_TYPES = ("STRING", "STRING")
    RETURN_NAMES = ("llm_prompt", "keywords")
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, extra, seed, rules=None, banned=None, **picks):
        L = _lists()
        rnd = random.Random(int(seed))
        bad = banned_of(banned if banned is not None else _read("banned_words.txt"))
        lines, dropped = [], []
        for c in CATS:
            v = str(picks.get(c) or NONE).strip()
            if v == RANDOM:
                v = rnd.choice(L[c]) if L[c] else NONE
            if not v or v == NONE:
                continue
            if hits(v, bad):
                dropped.append(v)
                continue
            lines.append(f"- {LABEL[c]}: {v}")
        ex = [x.strip() for x in str(extra or "").split(",") if x.strip()]
        ok = [x for x in ex if not hits(x, bad)]
        dropped += [x for x in ex if x not in ok]
        if ok:
            lines.append("- Extra: " + ", ".join(ok))
        kw = "\n".join(lines) or "- (no keywords: invent a friendly character)"
        if dropped:
            print(f"[DEOS] keywords dropped (banned): {', '.join(dropped)}")
        prompt = (rules if rules is not None and rules.strip() else _read("rules_character_description.txt")).strip()
        eyes = rnd.choice(EYE_COLOURS)
        harmony = rnd.choice(HARMONIES)
        prompt += "\n\nKEYWORDS:\n" + kw
        prompt += ("\n\nART DIRECTION (use exactly):\n- Eye colour: " + eyes + " (write this colour, not another)"
                   + "\n- Palette harmony: " + harmony + "\n\nWrite the CHARACTER DESCRIPTION now.")
        kw += "\n- Eyes: " + eyes + "\n- Palette: " + harmony
        return (prompt, kw)


class DEOSCleanDescription:
    """The LLM answer -> the CHARACTER DESCRIPTION paragraph (reasoning, titles and any sentence with a banned word removed)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"forceInput": True})}, "optional": {"banned": ("STRING", {"forceInput": True})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("description",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, text, banned=None):
        d = clean_answer(text, banned_of(banned if banned is not None else _read("banned_words.txt")))
        if not d:
            raise ValueError("The LLM gave no usable description: run it again (another seed)")
        return (d,)


class DEOSFillPrompt:
    """The concept prompt with {CHARACTER_DESCRIPTION} replaced (added at the end when the template has no marker)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"template": ("STRING", {"forceInput": True}), "description": ("STRING", {"forceInput": True})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("prompt",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, template, description):
        t = template or _read("concept_prompt_template.txt")
        if "{CHARACTER_DESCRIPTION}" in t:
            return (t.replace("{CHARACTER_DESCRIPTION}", description.strip()),)
        return (t.rstrip() + "\n\nCHARACTER DESCRIPTION: " + description.strip(),)


class DEOSSplitImage:
    """A sheet cut into equal columns: 2 (front | back) or 4 (the Model Sheet views, left to right)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "columns": ([2, 3, 4], {"default": 2})}}
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("view_1", "view_2", "view_3", "view_4")
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, image, columns):
        n = int(columns)
        w = image.shape[2]
        parts = [image[:, :, (w * i) // n:(w * (i + 1)) // n, :] for i in range(n)]
        while len(parts) < 4:
            parts.append(parts[-1])
        return tuple(parts[:4])


def _cid(t: str) -> str:
    return re.sub(r"[^A-Za-z0-9_\-]+", "_", str(t or "").strip()).strip("_") or "character"


class DEOSCharacterId:
    """The character's ID (the file names of every output start with it)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"character_id": ("STRING", {"default": "char_0001"})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("character_id",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, character_id):
        return (_cid(character_id),)


def _outdir(folder: str) -> Path:
    import folder_paths
    d = Path(folder_paths.get_output_directory()) / re.sub(r"[^A-Za-z0-9_\-/]+", "_", folder or "DEOS").strip("/")
    d.mkdir(parents=True, exist_ok=True)
    return d


class DEOSSaveImage:
    """Saves output/<folder>/<ID>_<suffix>.png with a fixed name (no counter): the game finds it by the character ID. Replaces an older one."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "character_id": ("STRING", {"forceInput": True}),
                             "suffix": ("STRING", {"default": "front"}), "folder": ("STRING", {"default": "DEOS"})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("file",)
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, image, character_id, suffix, folder):
        import numpy as np
        from PIL import Image
        import folder_paths
        d = _outdir(folder)
        name = f"{_cid(character_id)}_{_cid(suffix)}.png"
        arr = (image[0].cpu().numpy().clip(0, 1) * 255).round().astype(np.uint8)
        Image.fromarray(arr).save(d / name, compress_level=4)
        sub = os.path.relpath(d, folder_paths.get_output_directory()).replace("\\", "/")
        return {"ui": {"images": [{"filename": name, "subfolder": sub, "type": "output"}]}, "result": (str(d / name),)}


class DEOSSaveText:
    """Saves output/<folder>/<ID>_<suffix>.txt (the CHARACTER DESCRIPTION, the keywords) and shows it."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"text": ("STRING", {"forceInput": True}), "character_id": ("STRING", {"forceInput": True}),
                             "suffix": ("STRING", {"default": "description"}), "folder": ("STRING", {"default": "DEOS"})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("text",)
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, text, character_id, suffix, folder):
        p = _outdir(folder) / f"{_cid(character_id)}_{_cid(suffix)}.txt"
        p.write_text(text, encoding="utf-8")
        return {"ui": {"text": [text]}, "result": (text,)}


from .nodes3d import NODES3D, NAMES3D  # noqa: E402

# ---------------------------------------------------------------- x4: candidates + QA pick

QA_FAILS = ("hair_front", "ears_missing", "bare_torso", "pattern", "tail", "holding", "skin_fur", "anatomy")
HUMAN_RE = re.compile(r"\bhuman\b", re.I)
EYE_FAMILY = {"blue": "blue", "sky": "blue", "ice": "blue", "navy": "blue", "cyan": "blue", "azure": "blue", "grey": "blue", "gray": "blue",
              "turquoise": "blue green", "teal": "blue green", "aqua": "blue green",
              "green": "green", "emerald": "green", "olive": "green", "leaf": "green", "jade": "green", "lime": "green",
              "brown": "brown", "hazel": "brown", "chocolate": "brown", "dark": "brown", "black": "brown",
              "violet": "violet", "lilac": "violet", "purple": "violet", "lavender": "violet",
              "amber": "gold", "yellow": "gold", "gold": "gold", "golden": "gold", "honey": "gold", "orange": "gold"}


def _fam(colour: str) -> set:
    out = set()
    for w in re.findall(r"[a-z]+", (colour or "").lower()):
        out.update(EYE_FAMILY.get(w, "").split())
    return out


def _kw_value(keywords: str, label: str) -> str:
    m = re.search(r"(?im)^-\s*" + re.escape(label) + r"\s*:\s*(.+)$", keywords or "")
    return m.group(1).strip() if m else ""


def _json_of(text: str):
    t = re.sub(r"<think>.*?</think>", " ", str(text or ""), flags=re.S | re.I)
    m = re.search(r"\{.*\}", t, flags=re.S)
    if not m:
        return None, t
    raw = m.group(0)
    for cand in (raw, re.sub(r",\s*([}\]])", r"\1", raw.replace("True", "true").replace("False", "false"))):
        try:
            return json.loads(cand), t
        except ValueError:
            pass
    return None, t


def parse_qa(text: str, eyes: str = "", animal: bool = True) -> dict:
    """The QA model's answer -> {fails: [...], score, notes}. Ear / eye counts and the eye colour are judged here, not by the model.
    An answer that is not JSON counts as a failed check."""
    d, t = _json_of(text)
    if not isinstance(d, dict):
        return {"fails": ["no_json"], "warn": [], "score": 0.0, "notes": (t.strip()[:200] or "empty answer"), "ok_json": False}
    def yes(v):
        return v is True or str(v).strip().lower() in ("true", "yes", "1")
    def num(v):
        try:
            return int(float(v))
        except (TypeError, ValueError):
            return None
    fails = [k for k in QA_FAILS if yes(d.get(k))]
    ears, eyec = num(d.get("ear_count")), num(d.get("eye_count"))
    soft = []
    if ears is not None and (ears > 2 or (animal and ears < 2)):
        soft.append(f"ears={ears}")   # the count is unreliable (a hat brim over an ear): a warning; the comparison rejects real duplicates
    if eyec is not None and eyec != 2:
        fails.append(f"eyes={eyec}")
    seen = str(d.get("eye_colour", ""))
    want, got = _fam(eyes), _fam(seen)
    if want and got and not (want & got):
        fails.append(f"eye_colour={seen}")
    try:
        score = float(d.get("score", 0))
    except (TypeError, ValueError):
        score = 0.0
    warn = soft + (["species_wrong"] if yes(d.get("species_wrong")) else [])   # soft: lowers the order, never rejects on its own
    return {"fails": fails, "warn": warn, "score": max(0.0, min(10.0, score)), "notes": str(d.get("notes", ""))[:300], "ok_json": True}


def parse_compare(text: str, n: int) -> dict:
    """The comparison answer -> {rank: {i: position}, defects: {i: text}}."""
    d, _ = _json_of(text)
    rank, defects = {}, {}
    if isinstance(d, dict):
        for pos, v in enumerate(d.get("ranking") or []):
            try:
                i = int(v)
            except (TypeError, ValueError):
                continue
            if 1 <= i <= n and i not in rank:
                rank[i] = pos
        for k, v in (d.get("defects") or {}).items():
            try:
                i = int(k)
            except (TypeError, ValueError):
                continue
            if 1 <= i <= n and str(v).strip() and str(v).strip().lower() not in ("none", "no", "-"):
                defects[i] = str(v).strip()[:200]
    return {"rank": rank, "defects": defects, "notes": str((d or {}).get("notes", ""))[:300] if isinstance(d, dict) else ""}


class DEOSSeeds:
    """One seed -> 4 different seeds (one per candidate), and how many versions to render (1 = no QA, like DEOS_Concept)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"versions": ("INT", {"default": 4, "min": 1, "max": 4, "tooltip": "1 = a single render, no QA; 2-4 = render that many and keep the best"}),
                             "seed": ("INT", {"default": 0, "min": 0, "max": 2**31 - 1, "control_after_generate": True})}}
    RETURN_TYPES = ("INT", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("seed_1", "seed_2", "seed_3", "seed_4", "versions")
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, versions, seed):
        r = random.Random(int(seed))
        return tuple(r.randrange(0, 2**31 - 1) for _ in range(4)) + (max(1, min(4, int(versions))),)


class DEOSQAPrompt:
    """The QA template + this character (species, asked eye colour, description) -> the prompt for the vision model."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"template": ("STRING", {"forceInput": True}), "keywords": ("STRING", {"forceInput": True}),
                             "description": ("STRING", {"forceInput": True})}}
    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("qa_prompt",)
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def run(self, template, keywords, description):
        race = _kw_value(keywords, "Race") or "a cartoon character"
        eyes = _kw_value(keywords, "Eyes") or "the colour in the description"
        human = bool(HUMAN_RE.search(race))
        if human:
            ears = "always false (human character)."
            fur = "the human has fur or animal ears, or the hair looks like solid plastic instead of soft strands."
            species = race + " (a human child-like cartoon character)"
        else:
            ears = f"a {race} should show its ears clearly; true if they are hidden, covered by the headwear or missing."
            fur = "the face or body looks like smooth bare skin instead of soft fur (or feathers for a bird), or the hair or fur looks like solid plastic."
            species = f"an anthropomorphic {race}"
        t = (template or _read("qa_prompt.txt"))
        for k, v in (("{SPECIES}", species), ("{EYES}", eyes), ("{EARS_CHECK}", ears), ("{FUR_CHECK}", fur),
                     ("{DESCRIPTION}", re.sub(r"\s+", " ", description or "").strip())):
            t = t.replace(k, v)
        return (t,)


class DEOSFreeVRAM:
    """Pass-through for the candidates that unloads ComfyUI's models first (so the QA vision model fits after MiniMax H3).
    Lazy: only the first <versions> images are rendered; with 1 version nothing is unloaded (no QA follows)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"versions": ("INT", {"forceInput": True}), "image_1": ("IMAGE", {"lazy": True})},
                "optional": {f"image_{i}": ("IMAGE", {"lazy": True}) for i in (2, 3, 4)}}
    RETURN_TYPES = ("IMAGE", "IMAGE", "IMAGE", "IMAGE")
    RETURN_NAMES = ("image_1", "image_2", "image_3", "image_4")
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def check_lazy_status(self, versions, **kw):
        n = max(1, min(4, int(versions)))
        return [f"image_{i}" for i in range(1, n + 1) if kw.get(f"image_{i}") is None]

    def run(self, versions, image_1=None, image_2=None, image_3=None, image_4=None):
        if int(versions) > 1:
            try:
                import comfy.model_management as mm
                mm.unload_all_models()
                mm.soft_empty_cache()
            except Exception as e:   # noqa: BLE001
                print(f"[DEOS] free VRAM: {e}")
        return (image_1, image_2, image_3, image_4)


def _front_of(a):
    """Front view of a candidate: the left half of a front|back sheet (width >= 1.6 x height), or the whole image when it is a front view only."""
    return a[:, : a.shape[1] // 2] if a.shape[1] >= 1.6 * a.shape[0] else a


class DEOSCompareGrid:
    """The fronts of the candidates side by side with big numbers + the comparison prompt, for one vision-model call."""

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"versions": ("INT", {"forceInput": True}), "template": ("STRING", {"forceInput": True}),
                             "keywords": ("STRING", {"forceInput": True}), "image_1": ("IMAGE", {"lazy": True})},
                "optional": {f"image_{i}": ("IMAGE", {"lazy": True}) for i in (2, 3, 4)}}
    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("grid", "compare_prompt")
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def check_lazy_status(self, versions, template=None, keywords=None, **kw):
        n = max(1, min(4, int(versions)))
        return [f"image_{i}" for i in range(1, n + 1) if kw.get(f"image_{i}") is None]

    def run(self, versions, template, keywords, **kw):
        import numpy as np
        import torch
        from PIL import Image, ImageDraw, ImageFont
        n = max(1, min(4, int(versions)))
        tiles = []
        for i in range(1, n + 1):
            a = kw[f"image_{i}"][0].cpu().numpy()
            front = (_front_of(a).clip(0, 1) * 255).round().astype(np.uint8)
            im = Image.fromarray(front).convert("RGB")
            im = im.resize((768, round(768 * im.height / im.width)), Image.LANCZOS)
            dr = ImageDraw.Draw(im)
            try:
                font = ImageFont.load_default(size=120)
            except TypeError:
                font = ImageFont.load_default()
            dr.rectangle((0, 0, 150, 150), fill=(0, 0, 0))
            dr.text((35, 10), str(i), fill=(255, 255, 0), font=font)
            tiles.append(im)
        cols = 2 if n == 4 else n
        rows = (n + cols - 1) // cols
        tw, th = tiles[0].size
        g = Image.new("RGB", (tw * cols + 16 * (cols - 1), th * rows + 16 * (rows - 1)), (255, 255, 255))
        for k, im in enumerate(tiles):
            g.paste(im, ((k % cols) * (tw + 16), (k // cols) * (th + 16)))
        race = _kw_value(keywords, "Race") or "character"
        t = (template or _read("compare_prompt.txt")).replace("{N}", str(n)).replace("{LIST}", ", ".join(str(i) for i in range(1, n + 1)))
        t = t.replace("{SPECIES}", race)
        return (torch.from_numpy(np.asarray(g).astype(np.float32) / 255.0)[None], t)


class DEOSPickBest:
    """4 concept sheets + the QA answers -> the best sheet (fewest failed checks, then highest score).
    Writes <ID>_qa.txt; while testing it can also save the front of every rejected candidate (<ID>_rejected_<n>_front.png)."""

    @classmethod
    def INPUT_TYPES(cls):
        req = {"character_id": ("STRING", {"forceInput": True}), "versions": ("INT", {"forceInput": True})}
        for i in range(1, 5):
            req[f"image_{i}"] = ("IMAGE", {"lazy": True})
            req[f"qa_{i}"] = ("STRING", {"forceInput": True, "lazy": True})
        req["compare"] = ("STRING", {"forceInput": True, "lazy": True})
        req["keywords"] = ("STRING", {"forceInput": True})
        req["save_rejected"] = ("BOOLEAN", {"default": True, "tooltip": "Testing: save the front of the rejected candidates too"})
        req["error_if_all_fail"] = ("BOOLEAN", {"default": False, "tooltip": "Game: stop with an error when no candidate passes every check (the app resubmits)"})
        req["folder"] = ("STRING", {"default": "DEOS"})
        return {"required": req, "optional": {"seed_1": ("INT", {"forceInput": True}), "seed_2": ("INT", {"forceInput": True}),
                                              "seed_3": ("INT", {"forceInput": True}), "seed_4": ("INT", {"forceInput": True})}}
    RETURN_TYPES = ("IMAGE", "STRING", "INT")
    RETURN_NAMES = ("best", "report", "best_index")
    OUTPUT_NODE = True
    FUNCTION = "run"
    CATEGORY = "DEOS"

    def check_lazy_status(self, versions, **kw):
        n = max(1, min(4, int(versions)))
        need = [f"image_{i}" for i in range(1, n + 1)]
        if n > 1:
            need += [f"qa_{i}" for i in range(1, n + 1)] + ["compare"]
        return [k for k in need if kw.get(k) is None]

    def run(self, character_id, versions, keywords, save_rejected, error_if_all_fail, folder, compare=None, **kw):
        import numpy as np
        from PIL import Image
        import folder_paths
        cid = _cid(character_id)
        n = max(1, min(4, int(versions)))
        if n == 1:   # a single render: no QA, like DEOS_Concept
            return {"ui": {"text": ["1 version: no QA"]}, "result": (kw["image_1"], "1 version: no QA", 1)}
        eyes = _kw_value(keywords, "Eyes")
        animal = not HUMAN_RE.search(_kw_value(keywords, "Race") or "")
        cmp_ = parse_compare(compare, n)
        res = []
        for i in range(1, n + 1):
            r = parse_qa(kw.get(f"qa_{i}"), eyes, animal)
            r["i"], r["seed"] = i, kw.get(f"seed_{i}")
            if i in cmp_["defects"]:
                r["fails"].append("compare: " + cmp_["defects"][i])
            r["rank"] = cmp_["rank"].get(i, 9)
            res.append(r)
        best = min(res, key=lambda r: (len(r["fails"]), r["rank"], len(r["warn"]), -r["score"], r["i"]))
        lines = [f"character: {cid}   eyes asked: {eyes or '-'}", f"best: candidate {best['i']}" + ("" if not best["fails"] else "  (NO candidate passed every check)"),
                 f"comparison ranking: {sorted(cmp_['rank'], key=cmp_['rank'].get) or '-'}   {cmp_['notes']}", ""]
        for r in res:
            tag = "BEST" if r is best else "rejected"
            lines.append(f"[{r['i']}] {tag}  seed={r['seed']}  rank={r['rank'] + 1 if r['rank'] < 9 else '-'}  score={r['score']:g}  fails={', '.join(r['fails']) or 'none'}" + (f"  warn={', '.join(r['warn'])}" if r["warn"] else ""))
            if r["notes"]:
                lines.append(f"     {r['notes']}")
        report = "\n".join(lines)
        d = _outdir(folder)
        (d / f"{cid}_qa.txt").write_text(report + "\n\nRAW ANSWERS\n" + "\n---\n".join(str(kw.get(f'qa_{i}') or '') for i in range(1, n + 1)) + "\n---\nCOMPARE\n" + str(compare or ''), encoding="utf-8")
        ui = []
        sub = os.path.relpath(d, folder_paths.get_output_directory()).replace("\\", "/")
        if save_rejected:
            for r in res:
                if r is best:
                    continue
                img = kw[f"image_{r['i']}"][0].cpu().numpy()
                front = _front_of(img)
                name = f"{cid}_rejected_{r['i']}_front.png"
                Image.fromarray((front.clip(0, 1) * 255).round().astype(np.uint8)).save(d / name, compress_level=4)
                ui.append({"filename": name, "subfolder": sub, "type": "output"})
        print("[DEOS] QA\n" + report)
        if error_if_all_fail and best["fails"]:
            raise RuntimeError(f"DEOS QA: no candidate passed for {cid}. " + "; ".join(f"[{r['i']}] {', '.join(r['fails'])}" for r in res))
        return {"ui": {"images": ui, "text": [report]}, "result": (kw[f"image_{best['i']}"], report, best["i"])}


NODE_CLASS_MAPPINGS = {
    "DEOSText": DEOSText,
    "DEOSCharacterKeywords": DEOSCharacterKeywords,
    "DEOSCleanDescription": DEOSCleanDescription,
    "DEOSFillPrompt": DEOSFillPrompt,
    "DEOSSplitImage": DEOSSplitImage,
    "DEOSCharacterId": DEOSCharacterId,
    "DEOSSaveImage": DEOSSaveImage,
    "DEOSSaveText": DEOSSaveText,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "DEOSText": "DEOS Text",
    "DEOSCharacterKeywords": "DEOS Character Keywords",
    "DEOSCleanDescription": "DEOS Clean Description",
    "DEOSFillPrompt": "DEOS Fill Prompt",
    "DEOSSplitImage": "DEOS Split Image",
    "DEOSCharacterId": "DEOS Character ID",
    "DEOSSaveImage": "DEOS Save Image",
    "DEOSSaveText": "DEOS Save Text",
}
NODE_CLASS_MAPPINGS.update({"DEOSSeeds": DEOSSeeds, "DEOSQAPrompt": DEOSQAPrompt, "DEOSFreeVRAM": DEOSFreeVRAM, "DEOSPickBest": DEOSPickBest, "DEOSCompareGrid": DEOSCompareGrid})
NODE_DISPLAY_NAME_MAPPINGS.update({"DEOSSeeds": "DEOS Seeds x4", "DEOSQAPrompt": "DEOS QA Prompt", "DEOSFreeVRAM": "DEOS Free VRAM",
                                   "DEOSPickBest": "DEOS Pick Best (QA)", "DEOSCompareGrid": "DEOS Compare Grid"})
NODE_CLASS_MAPPINGS.update(NODES3D)
NODE_DISPLAY_NAME_MAPPINGS.update(NAMES3D)
