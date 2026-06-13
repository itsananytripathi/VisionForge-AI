# Contributing to VisionForge AI

Thank you for your interest in contributing to VisionForge AI!

## Code of Conduct

- Be respectful and inclusive
- Provide constructive feedback
- Focus on what is best for the community
- Show empathy towards other community members

## How to Contribute

### Reporting Bugs

1. Check existing issues to avoid duplicates
2. Create a new issue with:
   - Clear title and description
   - Steps to reproduce
   - Expected vs actual behavior
   - Environment details (OS, Python version, etc.)
   - Relevant logs or screenshots

### Suggesting Enhancements

1. Check existing feature requests
2. Create a new issue with:
   - Clear description of the enhancement
   - Use cases and benefits
   - Possible implementation approach
   - Examples or mockups if applicable

### Pull Requests

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/amazing-feature`)
3. Make your changes
4. Follow the coding standards below
5. Add tests for new functionality
6. Ensure all tests pass
7. Commit your changes (`git commit -m 'Add amazing feature'`)
8. Push to the branch (`git push origin feature/amazing-feature`)
9. Create a Pull Request

## Coding Standards

### Python Style

- Follow PEP 8 guidelines
- Use meaningful variable and function names
- Add docstrings to all functions and classes
- Keep functions focused and single-purpose
- Maximum line length: 127 characters

### Code Formatting

- Use Black for code formatting
- Run `black src/ tests/ app.py` before committing
- Configure your editor to use Black

### Type Hints

- Add type hints to function signatures
- Use `Optional` for nullable types
- Import from `typing` module

```python
from typing import List, Dict, Any, Optional

def process_image(image: np.ndarray, threshold: Optional[float] = None) -> Dict[str, Any]:
    """Process an image with optional threshold."""
    pass
```

### Documentation

- Add docstrings to all public functions and classes
- Use Google or NumPy docstring style
- Include parameter descriptions and return types
- Add usage examples for complex functions

```python
def detect_faces(image: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """
    Detect faces in an image using Haar Cascade classifiers.
    
    Args:
        image: Input image in BGR format (H, W, 3)
    
    Returns:
        List of bounding boxes as (x, y, width, height) tuples
    
    Example:
        >>> detector = FaceDetector()
        >>> faces = detector.detect_faces(image)
        >>> print(f"Detected {len(faces)} faces")
    """
    pass
```

## Testing

### Writing Tests

- Write tests for all new functionality
- Use pytest framework
- Place tests in the `tests/` directory
- Name test files as `test_<module>.py`
- Use descriptive test names

```python
def test_detect_faces_with_multiple_faces():
    """Test face detection with multiple faces in image."""
    detector = FaceDetector()
    image = load_test_image('multiple_faces.jpg')
    faces = detector.detect_faces(image)
    assert len(faces) == 3
```

### Running Tests

```bash
# Run all tests
pytest tests/ -v

# Run specific test file
pytest tests/test_face_detection.py -v

# Run with coverage
pytest tests/ --cov=src --cov-report=html
```

## Project Structure

```
VisionForge-AI/
├── app.py                      # Streamlit dashboard
├── src/                        # Source code
│   ├── __init__.py
│   ├── face_detection.py
│   ├── object_tracking.py
│   ├── lane_detection.py
│   ├── traffic_analysis.py
│   ├── analytics.py
│   ├── benchmarking.py
│   ├── visualization.py
│   └── utils.py
├── tests/                      # Test files
│   ├── __init__.py
│   ├── test_face_detection.py
│   ├── test_object_tracking.py
│   └── ...
├── docs/                       # Documentation
├── legacy/                     # Original demo code
└── requirements.txt
```

## Commit Messages

Follow conventional commit format:

```
<type>(<scope>): <subject>

<body>

<footer>
```

Types:
- `feat`: New feature
- `fix`: Bug fix
- `docs`: Documentation changes
- `style`: Code style changes (formatting)
- `refactor`: Code refactoring
- `test`: Test changes
- `chore`: Build process or auxiliary tool changes

Examples:
- `feat(face_detection): add emotion recognition`
- `fix(lane_detection): correct ROI mask calculation`
- `docs(readme): update installation instructions`

## Review Process

1. All PRs require at least one approval
2. CI checks must pass
3. Code review focuses on:
   - Code quality and style
   - Test coverage
   - Documentation
   - Performance implications
4. Address review comments promptly
5. Keep PRs focused and small

## Release Process

1. Update version number in `src/__init__.py`
2. Update CHANGELOG.md
3. Create git tag
4. Push to main branch
5. GitHub Actions will handle release

## Questions?

Feel free to open an issue for any questions about contributing!

## License

By contributing, you agree that your contributions will be licensed under the MIT License.
