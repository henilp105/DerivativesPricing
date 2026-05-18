# Contributing

This project welcomes contributions. Please ensure your changes maintain:

- Mathematical correctness and numerical stability
- Type safety and input validation
- Test coverage for new functionality
- Clean, documented code following PEP 257

## Development Setup

```bash
pip install -e .[dev]
pytest -v
```

## Code Style

- Use type hints for all public functions
- Include docstrings for all modules and public functions
- Keep functions focused and single-purpose
- Add tests for any new pricing models or numerical methods
