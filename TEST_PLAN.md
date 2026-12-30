# Test: 5 characters on the A100, 2D then 3D

Workflows (workflows/):
- `DEOS_Concept_x4.json`  2D v2: 4 FRONT candidates (1 MP) -> QA -> approved front -> BACK (from the front) -> LEFT (from front + back). Saves `<ID>_front/_back/_left.png`.
- `DEOS_Concept_x4_sheet_left.json`  2D v1+left: 4 front|back sheets (2 MP) -> QA -> split -> LEFT. Same outputs. Only to compare the back (A/B).
- `DEOS_3D_RunComfy.json`  3D: receives front, back and left. No MiniMax, no image generation.

Input assets (copy to the machine's ComfyUI/input):
- 2D machine: `2ViewCharacterSheet_Gen3_.png` (already there), `DEOS_leftview_silhouette.png`, `DEOS_backview_silhouette.png`.
- 3D machine: `DEOS_example_left.png` (default of the left node) + the 5 characters' front/back/left.

Steps
1. 2D machine (A100): load `DEOS_Concept_x4.json`, upload the 2 silhouettes, Cloud Save as `Deos2D-Character-Pipeline` (overwrite).
2. Run `tools/run_batch_2d.js` in the console: 5 characters (fixed seeds 101..105 and 201..205), logs seconds per character. Run the first one twice if you want cold vs warm.
3. Check per character: `<ID>_qa.txt`, front, back, left. Back = same outfit/hair/tail as the front? Left consistent with both?
4. (A/B) Load `DEOS_Concept_x4_sheet_left.json` and repeat with the same seeds; compare the backs and the time.
5. 3D machine (A100): upload the 15 pictures, load `DEOS_3D_RunComfy.json`, set nodes 107/108/113 (front/back/left) + node 1 (ID) per character, weights = auto, refine switch = false. Cloud Save as `DEOS3D-Character-Pipeline` (overwrite).
6. Measure total, per stage, RAM/VRAM; close the machines.

Pending / unmeasured
- VRAM: the back and left stages run after the Qwen QA; if MiniMax does not fit, add a DEOSFreeVRAM before the back sampler.
- With 1 version (no QA) the flow still works: front -> back -> left.
