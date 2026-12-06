# Contributing to PotholeVision

Thank you for your interest in contributing to PotholeVision!

## Development Setup

```bash
# Clone the repository
git clone https://github.com/yourusername/PotholeVision.git
cd PotholeVision

# Create virtual environment
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate

# Install dependencies
pip install -e .[dev]

# Run tests
pytest -v
```

## Code Style

- Follow PEP 8 guidelines
- Use type hints for all functions
- Write docstrings for all modules and public functions
- Minimum line length: 79 characters
- Maximum line length: 100 characters

## Pull Request Process

1. Create a feature branch from `main`
2. Make your changes with clear commit messages
3. Add tests for new functionality
4. Ensure all tests pass: `pytest -v`
5. Submit your pull request

## Testing

```bash
# Run all tests
pytest tests/

# Run specific test file
pytest tests/test_detector.py -v

# Run with coverage
pytest --cov=src tests/
```

## Project Structure

```
PotholeVision/
├── src/              # Source code
│   ├── cli.py        # Command-line interface
│   ├── model/      # Detection and verification models
│   ├── data/       # Data handling utilities
│   └── pipeline.py # Main detection pipeline
├── app/            # Streamlit web app
├── tests/           # Unit tests
├── docs/            # Documentation
└── examples/        # Example usage
```

## Reporting Issues

When reporting issues, please include:
- Python version
- Operating system
- Steps to reproduce
- Expected vs actual behavior
- Log output if applicable

## License

By contributing, you agree that your contributions will be licensed under AGPL-3.0.