# TorchSig Project Makefile
# =============================================================================
# uv-based workflow: https://docs.astral.sh/uv/
# Dependencies are installed from the locked uv.lock into ./.venv via
# `uv sync --locked`; tools are invoked through `uv run` (never bare, so the
# correct environment is always used). Requires uv — installed automatically
# by the `uv` target when missing. See README.md / CONTRIBUTING.md.
# =============================================================================

UV ?= uv
UVX ?= uvx

# Directories
SRC_DIR = torchsig
TEST_DIR = tests

# Cap local xdist workers
# override with:  PYTEST_NPROCS=8 make test   (or make test-notebooks-cpu)
PYTEST_NPROCS ?= 2

# Test mode: fast skips `slow` tests (and slow_no_gpu without a GPU)
TEST_MODE ?= fast

# Report configuration
JUNIT_REPORT ?= report.xml
COVERAGE_XML ?= coverage.xml
COVERAGE_TERM ?= term-missing

.DEFAULT_GOAL := help

##@ Setup

.PHONY: uv lock install
lock: uv ## Re-resolve and update uv.lock (commit the result)
	$(UV) lock

uv: ## Install uv if it's not present
	@command -v $(UV) >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh

install: uv ## Install locked dependencies (dev + notebooks extras) into ./.venv
	@echo "Installing locked dependencies from uv.lock..."
	$(UV) sync --locked --extra dev --extra notebooks
	@echo "Installation complete."

##@ Testing

.PHONY: test test-debug test-cov test-notebooks test-notebooks-cpu test-notebooks-gpu test-notebooks-clean clean-notebooks

test: ## Run the fast test suite (TEST_MODE=fast|full)
	@echo "Running tests ($(TEST_MODE) mode) with $(PYTEST_NPROCS) workers..."
	$(UV) run pytest \
		-n $(PYTEST_NPROCS) \
		--dist=loadfile \
		--ignore=benchmarks \
		--test-mode=$(TEST_MODE) \
		--junitxml=$(JUNIT_REPORT) \
		$(TEST_DIR)

test-debug: ## Run all tests sequentially
	@echo "Running tests (debug sequential)..."
	$(UV) run pytest \
		-n 0 \
		--junitxml=$(JUNIT_REPORT) \
		$(TEST_DIR)

test-cov: ## Run tests with coverage report
	@echo "Running tests with coverage (parallel)..."
	$(UV) run pytest \
		-n $(PYTEST_NPROCS) \
		--dist=loadfile \
		--ignore=benchmarks \
		--test-mode=$(TEST_MODE) \
		--junitxml=$(JUNIT_REPORT) \
		--cov=$(SRC_DIR) \
		--cov-report=xml:$(COVERAGE_XML) \
		--cov-report=$(COVERAGE_TERM) \
		$(TEST_DIR)

# test-notebooks target
# Notebooks are executed with pytest-nbmake (kernel-based, so magics like
# %matplotlib inline work) and run in parallel with pytest-xdist. The GPU
# training notebooks (detector, classifier) are kept separate from the CPU
# notebooks so they can run on the right runner. Use test-notebooks-cpu and
# test-notebooks-gpu; test-notebooks runs both.
#
# pytest-split can shard a group across multiple CI pods by recorded runtime
# (see the CI jobs). Locally, pytest-xdist (-n) parallelizes within one process.
NOTEBOOKS := $(wildcard examples/*.ipynb examples/*/*.ipynb)
GPU_NOTEBOOKS := \
	examples/detector_example.ipynb \
	examples/classifier_example.ipynb
CPU_NOTEBOOKS := $(filter-out $(GPU_NOTEBOOKS),$(NOTEBOOKS))

# Skip gnuradio-dependent notebooks at selection time when gnuradio isn't
# importable: nbmake treats a notebook that calls pytest.skip() as FAILED,
# so the skip must happen before selection. (GNURADIO_NOTEBOOKS stays empty
# when no notebook references gnuradio.)
GNURADIO_NOTEBOOKS := $(shell grep -rilE "import gnuradio|from gnuradio|generate_gnuradio_examples" $(NOTEBOOKS) 2>/dev/null)
GNURADIO_INSTALLED := $(shell [ -x .venv/bin/python ] && .venv/bin/python -c "import gnuradio" >/dev/null 2>&1 && echo yes || echo no)
ifeq ($(GNURADIO_INSTALLED),no)
  CPU_NOTEBOOKS := $(filter-out $(GNURADIO_NOTEBOOKS),$(CPU_NOTEBOOKS))
endif

# Optional pytest-split args, e.g. --splits 3 --group 1 (set by CI)
PYTEST_SPLIT_ARGS ?=

# Run everything (keeps the old target name working)
test-notebooks: test-notebooks-cpu test-notebooks-gpu

test-notebooks-cpu: ## Execute the CPU example notebooks
	@echo "Running CPU notebooks ($(PYTEST_NPROCS) workers)..."
	PYTHONPATH=$(PWD) $(UV) run pytest \
		--nbmake \
		-n $(PYTEST_NPROCS) \
		--dist loadfile \
		$(PYTEST_SPLIT_ARGS) \
		$(CPU_NOTEBOOKS)

test-notebooks-gpu: ## Execute the GPU example notebooks
	@echo "Running GPU notebooks ($(PYTEST_NPROCS) workers)..."
	PYTHONPATH=$(PWD) $(UV) run pytest \
		--nbmake \
		-n $(PYTEST_NPROCS) \
		--dist loadfile \
		$(PYTEST_SPLIT_ARGS) \
		$(GPU_NOTEBOOKS)

test-notebooks-clean: ## Remove stale notebook artifacts
	@echo "Removing stale notebook artifacts..."
	rm -f examples/**/*.executed .cleaned

clean-notebooks: ## Strip outputs from all notebooks
	@echo "🧽  Running nbclean on all notebooks…"
	$(UV) run nb-clean clean $(NOTEBOOKS) || { echo "❌ nb-clean failed – see the messages above"; exit 1; }

# The *file* that tells make the cleaning has finished.
# It is touched only after the clean step succeeded.
.cleaned: clean-notebooks
	touch $@

##@ Quality

.PHONY: lint format fix

lint: ## Run static analysis (ruff check)
	@echo "Running Ruff check..."
	$(UV) run ruff check $(SRC_DIR)

format: ## Auto-format code (ruff format)
	@echo "Formatting with Ruff..."
	$(UV) run ruff format $(SRC_DIR)

fix: ## Apply automatic fixes and formatting (ruff check --fix)
	@echo "Automatically fixing lint errors..."
	$(UV) run ruff check --fix $(SRC_DIR)
	$(UV) run ruff format $(SRC_DIR)

##@ Documentation

.PHONY: docs open-docs

docs: ## Build the HTML documentation (docs toolchain comes from the dev extra)
	cd docs && $(UV) run make html && cd ..

open-docs: docs ## Build the docs and open them in a browser
	echo "Opening docs in browser..."
	xdg-open docs/build/html/index.html || \
		open docs/build/html/index.html || \
		start docs/build/html/index.html || \
		firefox docs/build/html/index.html

##@ Build

.PHONY: build verify publish

build: ## Build source distribution (sdist) and wheel for PyPI
	$(UV) build

verify: build ## Validate distribution files and list them (pre-publish check)
	$(UVX) twine check dist/*
	ls -lh dist/

# NOTE: publishing to PyPI is irreversible. The release workflow
# (.github/workflows/publish.yml) is the preferred, audited path.
publish: verify ## Upload distribution files to PyPI (maintainers only)
	$(UV) publish

##@ Benchmarks

.PHONY: benchmarks benchmarks-clean

BENCHMARK_FILES = \
	benchmarks/benchmark_transforms_functional.py \
	benchmarks/benchmark_dataset_generation.py
BENCHMARK_DIR ?= .benchmarks
BENCHMARK_OUTPUT ?= $(BENCHMARK_DIR)/benchmark_output.txt
BENCHMARK_JSON ?= $(BENCHMARK_DIR)/benchmark.json

benchmarks: ## Run performance benchmarks
	@echo "Running benchmarks..."
	mkdir -p $(BENCHMARK_DIR)
	$(UV) run pytest $(BENCHMARK_FILES) \
		--benchmark-only \
		--benchmark-save=$(BENCHMARK_DIR) \
		--benchmark-json=$(BENCHMARK_JSON) \
		--benchmark-histogram \
		--benchmark-compare \
		-v \
		--no-cov 2>&1 | tee $(BENCHMARK_OUTPUT)

benchmarks-clean: ## Remove previous benchmark results
	@echo "Cleaning benchmark data..."
	rm -rf $(BENCHMARK_DIR)

##@ Maintenance

.PHONY: clean check-lfs

clean: ## Remove caches and temporary test artifacts
	@echo "Cleaning up..."
	# Remove Python cache files
	find . -type d -name "__pycache__" -exec rm -rf {} +
	find . -type f -name "*.pyc" -delete
	# Remove pytest and coverage artifacts
	rm -rf .pytest_cache .coverage htmlcov
	# Remove temporary directories created by file-handler tests
	# (Adjust the pattern if your tests use a different tmp naming convention)
	rm -fr "/tmp/pytest-of-$(USER)"
	# Remove generated polyphase weights without disturbing other cache entries
	@cache_dir="$$TORCHSIG_CACHE_DIR"; \
	if [ -z "$$cache_dir" ]; then \
		if [ "$$OS" = "Windows_NT" ] && [ -n "$$LOCALAPPDATA" ]; then \
			cache_dir="$$LOCALAPPDATA/torchsig"; \
		else \
			cache_dir="$${XDG_CACHE_HOME:-$$HOME/.cache}/torchsig"; \
		fi; \
	fi; \
	if [ -d "$$cache_dir" ]; then \
		find "$$cache_dir" -maxdepth 1 -type f \
			\( -name "torchsig_*_pfb_weights_num_branches_*_attenuation_db_*.npy" \
			-o -name ".torchsig_*_pfb_weights_num_branches_*_attenuation_db_*.npy.*" \) \
			-delete; \
	fi
	@echo "Cleanup complete."

check-lfs: ## Check for Git LFS references on the current branch
	@echo "🔍 Checking branch: $(shell git rev-parse --abbrev-ref HEAD) (post filter-repo)"
	@LFS_FOUND=0; \
	# 1. Check current .gitattributes \
	printf "\n1. Checking current .gitattributes...\n"; \
	if [ -f .gitattributes ]; then \
		if grep -q "filter=lfs" .gitattributes; then \
			printf "\033[0;31m   ❌ Current .gitattributes contains LFS rules\033[0m\n"; \
			LFS_FOUND=1; \
		else \
			printf "\033[0;32m   ✅ Current .gitattributes has no LFS rules\033[0m\n"; \
		fi; \
	else \
		printf "\033[0;32m   ✅ No .gitattributes file exists\033[0m\n"; \
	fi; \
	# 2. Check .gitattributes history on this branch. Use HEAD rather than \
	#    --all: this is a per-branch post-filter-repo check, and unrelated \
	#    refs may legitimately retain their pre-filter-repo history. \
	printf "\n2. Checking .gitattributes history on this branch...\n"; \
	HISTORY_COMMITS=$$(git rev-list --full-history HEAD -- .gitattributes 2>/dev/null); \
	if [ -n "$$HISTORY_COMMITS" ]; then \
		printf "   Found .gitattributes in branch history...\n"; \
		for commit in $$HISTORY_COMMITS; do \
			if git show "$$commit:.gitattributes" 2>/dev/null | grep -q "filter=lfs"; then \
				SHORT_COMMIT=$$(printf '%s' "$$commit" | cut -c1-7); \
				printf "\033[0;31m   ❌ LFS rule found in .gitattributes (commit: $$SHORT_COMMIT)\033[0m\n"; \
				LFS_FOUND=1; \
			fi; \
		done; \
	else \
		printf "\033[0;32m   ✅ No .gitattributes in branch history\033[0m\n"; \
	fi; \
	# 3. Check for LFS pointers in current files. Read the file list via \
	#    redirection (not a pipeline) so LFS_FOUND updates stay in this shell. \
	printf "\n3. Checking current files for LFS pointers...\n"; \
	POINTER_FOUND=0; \
	TMP_FILES=$$(mktemp) || { \
		printf "\033[0;31m   ❌ Could not create temporary file for LFS pointer scan\033[0m\n"; \
		exit 1; \
	}; \
	if ! git ls-tree -r HEAD --name-only > "$$TMP_FILES" 2>/dev/null; then \
		printf "\033[0;31m   ❌ Could not list files for LFS pointer scan\033[0m\n"; \
		rm -f "$$TMP_FILES"; \
		exit 1; \
	fi; \
	SCAN_STATUS=0; \
	while IFS= read -r file; do \
		if [ "$$file" = ".gitattributes" ]; then continue; fi; \
		content=$$(git cat-file -p "HEAD:$$file" 2>/dev/null | head -n 1); \
		case "$$content" in \
			"version https://git-lfs.github.com/spec/v1"*) \
				printf "\033[0;31m   ❌ LFS pointer found in current file: $$file\033[0m\n"; \
				POINTER_FOUND=1; \
				;; \
		esac; \
		: ; \
	done < "$$TMP_FILES" || SCAN_STATUS=$$?; \
	if [ "$$SCAN_STATUS" -ne 0 ]; then \
		printf "\033[0;31m   ❌ Could not read file list for LFS pointer scan\033[0m\n"; \
		rm -f "$$TMP_FILES"; \
		exit 1; \
	fi; \
	rm -f "$$TMP_FILES"; \
	if [ "$$POINTER_FOUND" -eq 0 ]; then \
		printf "\033[0;32m   ✅ No LFS pointers in current files\033[0m\n"; \
	else \
		LFS_FOUND=1; \
	fi; \
	# 4. Check Git LFS cache \
	printf "\n4. Checking Git LFS cache...\n"; \
	if [ -d .git/lfs/objects ]; then \
		LFS_OBJECTS=$$(find .git/lfs/objects -type f 2>/dev/null | wc -l | tr -d ' '); \
		if [ "$$LFS_OBJECTS" -gt 0 ]; then \
			printf "\033[0;31m   ❌ Found $$LFS_OBJECTS LFS objects in .git/lfs/objects\033[0m\n"; \
			LFS_FOUND=1; \
		else \
			printf "\033[0;32m   ✅ No LFS objects in cache\033[0m\n"; \
		fi; \
	else \
		printf "\033[0;32m   ✅ No LFS cache directory\033[0m\n"; \
	fi; \
	# 5. Check repository-local Git config. System/global filter.lfs entries \
	#    come from the git-lfs installation and are not repo-specific. \
	printf "\n5. Checking Git config...\n"; \
	if git config --local --get-regexp '^filter\.lfs\.' >/dev/null 2>&1; then \
		printf "\033[0;31m   ❌ LFS filter found in repository-local Git config\033[0m\n"; \
		LFS_FOUND=1; \
		git config --local --get-regexp '^filter\.lfs\.' | while read -r key value; do \
			printf "\033[0;31m      $$key=$$value\033[0m\n"; \
		done; \
	else \
		printf "\033[0;32m   ✅ No LFS filter in repository-local Git config\033[0m\n"; \
	fi; \
	# Final result \
	printf "\n=== Summary for $(shell git rev-parse --abbrev-ref HEAD) (post filter-repo) ===\n"; \
	if [ "$$LFS_FOUND" -eq 0 ]; then \
		printf "\033[0;32m✅ No active Git LFS objects or references found on this branch\033[0m\n"; \
		printf "\033[0;32m   (Other refs may retain pre-filter-repo history; they are out of scope)\033[0m\n"; \
		exit 0; \
	else \
		printf "\033[0;31m❌ Active Git LFS references still exist\033[0m\n"; \
		printf "\033[1;33m   To fix:\033[0m\n"; \
		printf "\033[1;33m   1. Remove LFS config: git config --local --remove-section filter.lfs\033[0m\n"; \
		printf "\033[1;33m   2. Prune LFS cache: git lfs prune\033[0m\n"; \
		printf "\033[1;33m   3. If branch history needs cleaning, get approval before running git filter-repo\033[0m\n"; \
		exit 1; \
	fi

##@ Help

.PHONY: help
help: ## Display this help
	@awk 'BEGIN {FS = ":.*##"; printf "\nUsage:\n  make <target>\033[36m\033[0m\n"} /^[a-zA-Z_-]+:.*?##/ { printf "  \033[36m%-22s\033[0m %s\n", $$1, $$2 } /^##@/ { printf "\n\033[1m%s\033[0m\n", substr($$0, 5) } ' $(MAKEFILE_LIST)

# TorchSig project notes:
# - Use 'make install' when first setting up the repo.
# - Use 'make test' before every commit.
# - Use 'make clean' if you encounter weird filesystem issues.
