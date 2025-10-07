.PHONY: help setup install dev run dev-run test test-cov lint format clean

# ----------------------
# Help / Default Target
# ----------------------
help:
	@echo "🚀 ND AI Agent - Available Commands:"
	@echo ""
	@echo "  make setup       - First-time setup (install dependencies + environment)"
	@echo "  make install     - Install production dependencies"
	@echo "  make dev         - Install development dependencies"
	@echo "  make run         - Run Streamlit UI"
	@echo "  make dev-run     - Run Streamlit UI with auto-reload"
	@echo "  make test        - Run all tests"
	@echo "  make test-cov    - Run tests with coverage report"
	@echo "  make lint        - Run linting and formatting checks"
	@echo "  make format      - Auto-format code"
	@echo "  make clean       - Clean temporary and cache files"

# ----------------------
# Setup / Installation
# ----------------------
setup: install
	@echo "📝 Setting up environment..."
	@if [ ! -f .env ]; then \
		cp .env.example .env; \
		echo "✅ Created .env file. Please update it with your API keys."; \
	else \
		echo "ℹ️  .env file already exists."; \
	fi
	@echo "🎉 Setup complete!"

install:
	@echo "📦 Installing production dependencies..."
	uv sync

dev:
	@echo "🔧 Installing development dependencies..."
	uv sync --dev

# ----------------------
# Run / Dev Server
# ----------------------
run:
	@echo "🎯 Starting ND AI Agent..."
	uv run python -m streamlit run packages/nd_ui_agent/app.py

dev-run:
	@echo "🔥 Starting dev server with auto-reload..."
	uv run python -m streamlit run packages/nd_ui_agent/app.py --server.runOnSave true

# ----------------------
# Testing
# ----------------------
test:
	@echo "🧪 Running tests..."
	uv run pytest tests/ -v

test-cov:
	@echo "📊 Running tests with coverage..."
	uv run pytest tests/ --cov=packages/ --cov-report=html

# ----------------------
# Linting & Formatting
# ----------------------
lint:
	@echo "🔍 Linting code..."
	uv run flake8 packages/ tests/ --max-line-length=88
	uv run black packages/ tests/ --check
	uv run isort packages/ tests/ --check-only

format:
	@echo "✨ Formatting code..."
	uv run black packages/ tests/
	uv run isort packages/ tests/

# ----------------------
# Clean
# ----------------------
clean:
	@echo "🧹 Cleaning temporary and cache files..."
	rm -rf .pytest_cache/ htmlcov/ .coverage
	find packages/ tests/ -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find packages/ tests/ -type f -name "*.pyc" -delete
