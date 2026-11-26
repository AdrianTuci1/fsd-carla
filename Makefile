.PHONY: test lint tf-fmt tf-cloudrun-plan tf-cloudrun-apply tf-verda-plan modal-download-mini modal-precompute modal-train-policy modal-train-rv ui-local-smoke

PYTHON ?= uv run --python 3.11

test:
	$(PYTHON) --with torch --with numpy --with opencv-python-headless --with pyyaml --with einops --with fastapi --with httpx --with websockets --with pytest pytest -q

lint:
	$(PYTHON) --with ruff ruff check .

tf-fmt:
	terraform fmt -recursive infra/terraform/

tf-cloudrun-plan:
	cd infra/terraform/gcp_cloudrun && terraform init && terraform plan

tf-cloudrun-apply:
	cd infra/terraform/gcp_cloudrun && terraform init && terraform apply

tf-verda-plan:
	cd infra/terraform/verda && terraform init && terraform plan

modal-download-mini:
	modal run infra/modal/train_modal.py::download_bench2drive --subset mini --max-clips 10 --include-depth

modal-precompute:
	modal run infra/modal/train_modal.py::precompute_latents --dataset bench2drive_mini

modal-train-policy:
	modal run infra/modal/train_modal.py::train_policy --epochs 20 --dataset bench2drive_v004

modal-train-rv:
	modal run infra/modal/train_modal.py::train_reality_view --stage flow --epochs 30

ui-local-smoke:
	SIM_BACKEND=synthetic $(PYTHON) --with torch --with numpy --with opencv-python-headless --with pyyaml --with einops --with fastapi --with uvicorn --with websockets uvicorn inference.app_ui:app --host 127.0.0.1 --port 8080
