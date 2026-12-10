# Convenience targets. Each one is a single command you could also run by hand.
.PHONY: setup build test eval eval-recsys eval-live serve cli docker-build docker-run deploy lint

setup:        ## install all deps (incl. the offline "build" extra)
	uv sync --extra build
build:        ## generate data (if missing) + embeddings/FAISS/co-occurrence artifacts
	uv run --extra build python -m recsys.build
lint:
	uv run ruff check .
test:
	uv run pytest -q
eval:         ## offline eval with the fake LLM (what CI gates on)
	uv run python -m evals.run --mode fake
eval-recsys:  ## offline recommender eval: held-out carts vs popularity/random baselines
	uv run python -m evals.recsys_offline
eval-live:    ## real Gemini agent + Gemini judge (needs GOOGLE_API_KEY)
	uv run python -m evals.run --mode gemini
cli:
	uv run python -m agent.cli --trace
serve:
	uv run uvicorn api.main:app --reload --port 8080
docker-build:
	docker build -t shopping-assistant .
docker-run:   ## add -e GOOGLE_API_KEY=$$GOOGLE_API_KEY to use Gemini
	docker run --rm -p 8080:8080 -e LLM_MODE=fake shopping-assistant
deploy:       ## PROJECT_ID=... make deploy   (see deploy/README.md)
	./deploy/deploy.sh
