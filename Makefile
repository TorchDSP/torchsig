# ==============================================================================
# TorchSig Project Makefile
# ==============================================================================

# --- Variables ---
VENV = .venv
# Prefer the project virtual environment when present; fall back to python3.
PYTHON = $(if $(wildcard $(VENV)/bin/python),$(VENV)/bin/python,python3)
PIP = $(PYTHON) -m pip
PYTEST = $(PYTHON) -m pytest

# Directories
SRC_DIR = torchsig
TEST_DIR = tests
# Cap local xdist workers
# override with:  PYTEST_NPROCS=8 make test
PYTEST_NPROCS ?= 2

# --- Phony Targets ---
# .PHONY tells Make that these are "commands" and not "files" on disk.
# This prevents conflicts if you have a folder named 'tests' or 'clean'.
.PHONY: install build verify publish test test-debug test-cov test-notebooks test-notebooks-clean \
		clean-notebooks lint format fix clean docs open-docs help benchmarks benchmarks-clean check-lfs

# Default target: show help
help:
	@echo "TorchSig Project Orchestration"
	@echo "-----------------------------"
	@echo "Usage: make [target]"
	@echo ""
	@echo "Targets:"
	@echo "  install    Install dependencies and the package in editable mode"
	@echo "  build      Builds source distribution (sdist) and wheel for PyPI"
	@echo "  verify     Validates distribution files and lists them (pre-publish check)"
	@echo "  publish    Uploads distribution files to PyPI"
	@echo "  test       Run all tests in the $(TEST_DIR) directory in parallel"
	@echo "  test-debug Run all tests in the $(TEST_DIR) directory sequentially"
	@echo "  test-cov   Run tests and generate a coverage report"
	@echo "  test-notebooks"
	@echo "             Executes all Jupyter notebooks to verify they run without errors."
	@echo "  test-notebooks-clean"
	@echo "             Removes stamp files created by notebook execution"
	@echo "  clean-notebooks"
	@echo "             Removes all output from executed notebooks"
	@echo "  lint       Run static analysis (ruff check)"
	@echo "  format     Auto-format code (ruff format)"
	@echo "  fix        Apply automatic fixes and formatting (ruff check --fix)"
	@echo "  docs       Builds the HTML documentation"
	@echo "  open-docs  Opens the built documentation in the default browser"
	@echo "  benchmarks Runs the benchmarks"
	@echo "  benchmarks-clean"
	@echo "             Removes previous benchmark results"
	@echo "  check-lfs  Checks for Git LFS references on the current branch"
	@echo "  clean      Remove caches and temporary test artifacts"
	@echo "  help       Show this help message"

# --- Targets ---

# Setup
# uv-first, pip fallback. Both managers install the same `.[dev,notebooks]`
# extras, so the runtime, dev, and notebook test dependencies (including
# nbmake/pytest-split and opencv-python-headless from the core dependencies in
# pyproject.toml) are identical regardless of which manager is used. If uv is
# available we manage a project virtual environment (`.venv`);
# if uv is absent we fall back to plain `pip install`; in that case the user is
# responsible for providing/activating their own virtual environment.
install:
	@echo "Installing dependencies..."
	@if command -v uv >/dev/null 2>&1; then \
		echo "Creating uv-managed virtual environment..."; \
		uv venv --allow-existing $(VENV); \
		uv pip install --python $(VENV)/bin/python -e ".[dev,notebooks]"; \
	else \
		echo "uv not found; installing with pip (provide your own venv)..."; \
		$(PIP) install -e ".[dev,notebooks]"; \
	fi
	@echo "Installation complete."


# Build
build: .build-stamp

.build-stamp:
	pip install --upgrade build
	python -m build --sdist --wheel

verify: build
	twine check dist/*
	ls -lh dist/

publish: verify
	twine check dist/*
	twine upload dist/*


# Testing
TEST_MODE ?= fast

# Report configuration
JUNIT_REPORT ?= report.xml
COVERAGE_XML ?= coverage.xml
COVERAGE_TERM ?= term-missing

test:
	@echo "Running tests ($(TEST_MODE) mode) with $(PYTEST_NPROCS) workers..."
	$(PYTEST) \
		-n $(PYTEST_NPROCS) \
		--dist=loadfile \
		--ignore=benchmarks \
		--test-mode=$(TEST_MODE) \
		--junitxml=$(JUNIT_REPORT) \
		$(TEST_DIR)

test-debug:
	@echo "Running tests (debug sequential)..."
	$(PYTEST) \
		-n 0 \
		--junitxml=$(JUNIT_REPORT) \
		$(TEST_DIR)

test-cov:
	@echo "Running tests with coverage (parallel)..."
	$(PYTEST) \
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
GNURADIO_INSTALLED := $(shell $(VENV)/bin/python -c "import gnuradio" >/dev/null 2>&1 && echo yes || echo no)
ifeq ($(GNURADIO_INSTALLED),no)
  CPU_NOTEBOOKS := $(filter-out $(GNURADIO_NOTEBOOKS),$(CPU_NOTEBOOKS))
endif

# Cap local xdist workers (override with: PYTEST_NPROCS=8 make test-notebooks-cpu)
PYTEST_NPROCS ?= 4

# Optional pytest-split args, e.g. --splits 3 --group 1 (set by CI)
PYTEST_SPLIT_ARGS ?=

.PHONY: test-notebooks test-notebooks-cpu test-notebooks-gpu test-notebooks-clean

# Run everything (keeps the old target name working)
test-notebooks: test-notebooks-cpu test-notebooks-gpu

test-notebooks-cpu:
	@echo "Running CPU notebooks ($(PYTEST_NPROCS) workers)..."
	PYTHONPATH=$(PWD) $(PYTEST) \
		--nbmake \
		-n $(PYTEST_NPROCS) \
		--dist loadfile \
		$(PYTEST_SPLIT_ARGS) \
		$(CPU_NOTEBOOKS)

test-notebooks-gpu:
	@echo "Running GPU notebooks ($(PYTEST_NPROCS) workers)..."
	PYTHONPATH=$(PWD) $(PYTEST) \
		--nbmake \
		-n $(PYTEST_NPROCS) \
		--dist loadfile \
		$(PYTEST_SPLIT_ARGS) \
		$(GPU_NOTEBOOKS)

test-notebooks-clean:
	@echo "Removing stale notebook artifacts..."
	rm -f examples/**/*.executed .cleaned


clean-notebooks:
	echo "🧽  Running nbclean on all notebooks…"
	nb-clean clean $(NOTEBOOKS) || { echo "❌ nb-clean failed – see the messages above"; exit 1; }

# The *file* that tells make the cleaning has finished.
# It is touched only after the clean step succeeded.
.cleaned: clean-notebooks
	touch $@


# Quality Assurance
lint:
	@echo "Running Ruff check..."
	$(PYTHON) -m ruff check $(SRC_DIR)

format:
	@echo "Formatting with Ruff..."
	$(PYTHON) -m ruff format $(SRC_DIR)

fix:
	@echo "Automatically fixing lint errors..."
	$(PYTHON) -m ruff check --fix $(SRC_DIR)
	$(PYTHON) -m ruff format $(SRC_DIR)


# Docs
# Prefer the project virtual environment when it exists, while retaining any
# already-active environment as a fallback.
docs:
	cd docs && PATH="$(CURDIR)/$(VENV)/bin:$$PATH" $(MAKE) html && cd ..

open-docs: docs
	echo "Opening docs in browser..."
	xdg-open docs/build/html/index.html || \
		open docs/build/html/index.html || \
		start docs/build/html/index.html || \
		firefox docs/build/html/index.html

# Benchmarks
BENCHMARK_FILES = \
	benchmarks/benchmark_transforms_functional.py \
	benchmarks/benchmark_dataset_generation.py
BENCHMARK_DIR ?= .benchmarks
BENCHMARK_OUTPUT ?= $(BENCHMARK_DIR)/benchmark_output.txt
BENCHMARK_JSON ?= $(BENCHMARK_DIR)/benchmark.json

benchmarks:  ## Run performance benchmarks
	@echo "Running benchmarks..."
	mkdir -p $(BENCHMARK_DIR)
	$(PYTEST) $(BENCHMARK_FILES) \
		--benchmark-only \
		--benchmark-save=$(BENCHMARK_DIR) \
		--benchmark-json=$(BENCHMARK_JSON) \
		--benchmark-histogram \
		--benchmark-compare \
		-v \
		--no-cov 2>&1 | tee $(BENCHMARK_OUTPUT)


benchmarks-clean:  ## Remove benchmark data
	@echo "Cleaning benchmark data..."
	rm -rf $(BENCHMARK_DIR)


# Maintenance
clean:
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

check-lfs:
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



# ==============================================================================
# Notes:
# - Use 'make install' when first setting up the repo.
# - Use 'make test' before every commit.
# - Use 'make clean' if you encounter weird filesystem issues.
# ==============================================================================

