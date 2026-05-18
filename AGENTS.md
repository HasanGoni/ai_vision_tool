# AGENTS.md

## Cursor Cloud specific instructions

### Overview

This is a Python computer vision pipeline library (AI Vision Tool) that combines DINOv3, SAM2, and Grounding DINO for custom reference-based object detection and segmentation. There are no web servers, databases, or Docker containers — it is a standalone Python library with a CLI entry point.

### Running the application

- **Package import**: `from ai_vision_tool.pipelines.custom_grounding import CustomGroundingPipeline`
- **CLI**: `ai-vision-detect` (requires `--reference` and `--target` image args)
- **Module entrypoints**: `python -m ai_vision_tool.pipelines.custom_grounding`, `python -m ai_vision_tool.utils.preprocessing`, `python -m ai_vision_tool.utils.visualization`

### Lint and tests

- **Lint**: `flake8 ai_vision_tool/ --max-line-length=120` and `black --check ai_vision_tool/`
- **Tests**: `pytest` (no test files exist yet; pytest is configured as a dev dependency)
- Ensure `~/.local/bin` is on `PATH` for `flake8`, `black`, and `pytest` executables.

### Known issues

- `create_comparison_view()` in `ai_vision_tool/utils/visualization.py` uses the deprecated `fig.canvas.tostring_rgb()` matplotlib API. This fails with matplotlib >= 3.8. Use `fig.canvas.buffer_rgba()` as a replacement if fixing.
- The Cloud Agent VM has no GPU; set `device="cpu"` when initializing models. Model weight downloads (DINOv3 via torch.hub, SAM2 ~375MB, GroundingDINO ~700MB) happen on first use and require internet access.

### Dependencies

Core dependencies are in `requirements.txt`. Additionally:
- SAM2: `pip install git+https://github.com/facebookresearch/segment-anything-2.git`
- Grounding DINO: `pip install git+https://github.com/IDEA-Research/GroundingDINO.git`
- Dev extras (pytest, black, flake8, jupyter): `pip install -e ".[dev]"`
