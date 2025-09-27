# Testing Guide

This document provides comprehensive information about testing the MLOps project.

## Test Structure

```
tests/
├── unit/                    # Unit tests
│   ├── test_data_collection.py
│   ├── test_data_preprocessing.py
│   ├── test_feature_engineering.py
│   ├── test_model_training.py
│   └── test_api.py
├── integration/            # Integration tests
│   ├── test_end_to_end_pipeline.py
│   └── test_api_integration.py
├── conftest.py             # Shared fixtures
└── README.md              # This file
```

## Test Categories

### Unit Tests
- **Data Collection**: Test data generation, validation, and loading
- **Data Preprocessing**: Test cleaning, encoding, scaling, and splitting
- **Feature Engineering**: Test feature creation, selection, and transformation
- **Model Training**: Test model training, hyperparameter tuning, and evaluation
- **API**: Test API endpoints, validation, and error handling

### Integration Tests
- **End-to-End Pipeline**: Test complete MLOps pipeline
- **API Integration**: Test API with real data and models

## Running Tests

### Prerequisites

```bash
# Install test dependencies
pip install pytest pytest-cov pytest-xdist

# Install project dependencies
pip install -r requirements.txt
```

### Basic Test Commands

```bash
# Run all tests
pytest

# Run unit tests only
pytest tests/unit/

# Run integration tests only
pytest tests/integration/

# Run with coverage
pytest --cov=src --cov-report=html

# Run in parallel
pytest -n auto

# Run specific test file
pytest tests/unit/test_data_collection.py

# Run specific test function
pytest tests/unit/test_data_collection.py::TestDataCollector::test_generate_synthetic_data
```

### Using the Test Runner Script

```bash
# Run all tests
python scripts/run_tests.py

# Run unit tests only
python scripts/run_tests.py --type unit

# Run integration tests only
python scripts/run_tests.py --type integration

# Run with coverage
python scripts/run_tests.py --coverage

# Run with HTML coverage report
python scripts/run_tests.py --coverage --html-report

# Run in parallel
python scripts/run_tests.py --parallel

# Run with verbose output
python scripts/run_tests.py --verbose
```

### Test Markers

```bash
# Run only unit tests
pytest -m unit

# Run only integration tests
pytest -m integration

# Run only API tests
pytest -m api

# Run only model tests
pytest -m model

# Run only data tests
pytest -m data

# Run only feature engineering tests
pytest -m features

# Skip slow tests
pytest -m "not slow"
```

## Test Coverage

The project aims for 80%+ test coverage across all modules:

- **Data Collection**: 90%+ coverage
- **Data Preprocessing**: 85%+ coverage
- **Feature Engineering**: 80%+ coverage
- **Model Training**: 75%+ coverage
- **API**: 90%+ coverage

### Coverage Reports

```bash
# Generate HTML coverage report
pytest --cov=src --cov-report=html

# Generate XML coverage report
pytest --cov=src --cov-report=xml

# Generate terminal coverage report
pytest --cov=src --cov-report=term-missing
```

## Test Fixtures

### Available Fixtures

- `temp_dir`: Temporary directory for testing
- `sample_data`: Sample customer data (100 records)
- `sample_customer_data`: Single customer data for API testing
- `mock_model`: Mock ML model for testing
- `mock_mlflow`: Mock MLflow for testing
- `mock_optuna`: Mock Optuna for testing
- `test_config`: Test configuration
- `test_data_with_missing`: Data with missing values
- `test_data_with_outliers`: Data with outliers
- `test_data_imbalanced`: Imbalanced data
- `test_data_small`: Small dataset for quick tests

### Using Fixtures

```python
def test_data_collection(temp_dir, sample_data):
    """Test data collection with fixtures."""
    collector = DataCollector(str(temp_dir))
    # Use sample_data fixture
    assert len(sample_data) == 100
```

## Test Data

### Sample Data Structure

The test data includes:
- **Customer Demographics**: age, gender, education, marital_status
- **Financial Information**: income, monthly_charges, total_charges
- **Service Information**: contract_type, internet_service, phone_service
- **Usage Patterns**: calls_made, calls_duration, data_usage_gb
- **Support Information**: support_tickets, last_interaction_days
- **Target Variable**: churn (0 or 1)

### Data Quality Tests

- **Missing Values**: Test handling of missing data
- **Outliers**: Test outlier detection and handling
- **Data Types**: Test data type validation
- **Ranges**: Test value range validation
- **Imbalance**: Test handling of imbalanced datasets

## Mocking and Stubbing

### External Dependencies

The tests mock external dependencies:

- **MLflow**: Experiment tracking
- **Optuna**: Hyperparameter optimization
- **Cloud Services**: AWS, Azure, GCP
- **Databases**: PostgreSQL, Redis
- **APIs**: External API calls

### Example Mocking

```python
@patch('mlflow.set_experiment')
@patch('mlflow.start_run')
def test_model_training(mock_start_run, mock_set_experiment):
    """Test model training with mocked MLflow."""
    trainer = ModelTrainer()
    # Test without actual MLflow calls
```

## Performance Testing

### Load Testing

```bash
# Run performance tests
pytest tests/integration/test_performance.py

# Run with timing
pytest --durations=10
```

### Memory Testing

```bash
# Run memory tests
pytest tests/integration/test_memory.py

# Profile memory usage
python -m memory_profiler scripts/run_pipeline.py
```

## Continuous Integration

### GitHub Actions

The project includes GitHub Actions workflows for:

- **Code Quality**: Linting, formatting, type checking
- **Testing**: Unit tests, integration tests
- **Coverage**: Coverage reporting
- **Security**: Dependency scanning

### Local CI Simulation

```bash
# Run all CI checks
python scripts/run_tests.py --type all --coverage --html-report

# Run security checks
bandit -r src/
safety check

# Run code quality checks
black --check .
flake8 .
mypy src/
```

## Debugging Tests

### Verbose Output

```bash
# Run with verbose output
pytest -v

# Run with extra verbose output
pytest -vv

# Run with print statements
pytest -s
```

### Debugging Specific Tests

```bash
# Run with debugger
pytest --pdb

# Run with trace
pytest --trace

# Run with capture disabled
pytest -s
```

### Test Logging

```bash
# Run with logging
pytest --log-cli-level=INFO

# Run with specific log level
pytest --log-cli-level=DEBUG
```

## Best Practices

### Test Organization

1. **One test per function**: Each test should test one specific behavior
2. **Descriptive names**: Test names should clearly describe what is being tested
3. **Arrange-Act-Assert**: Structure tests with clear setup, execution, and verification
4. **Independent tests**: Tests should not depend on each other
5. **Fast tests**: Unit tests should run quickly

### Test Data

1. **Minimal data**: Use the smallest dataset that tests the functionality
2. **Realistic data**: Use data that represents real-world scenarios
3. **Edge cases**: Test boundary conditions and edge cases
4. **Clean data**: Ensure test data is clean and valid

### Assertions

1. **Specific assertions**: Use specific assertions rather than generic ones
2. **Multiple assertions**: Test multiple aspects of the result
3. **Error messages**: Include descriptive error messages
4. **Type checking**: Verify data types and structures

### Mocking

1. **Mock external dependencies**: Don't make real API calls in tests
2. **Mock at the right level**: Mock at the interface level
3. **Verify interactions**: Check that mocked methods are called correctly
4. **Clean up**: Ensure mocks are properly cleaned up

## Troubleshooting

### Common Issues

1. **Import errors**: Ensure src is in Python path
2. **Missing dependencies**: Install all required packages
3. **Path issues**: Use absolute paths for test files
4. **Data issues**: Ensure test data is valid and complete

### Test Failures

1. **Check error messages**: Read the full error output
2. **Verify test data**: Ensure test data is correct
3. **Check dependencies**: Verify all dependencies are installed
4. **Run individually**: Run failing tests individually

### Performance Issues

1. **Use smaller datasets**: Reduce test data size
2. **Mock expensive operations**: Mock database calls, API calls
3. **Run in parallel**: Use pytest-xdist for parallel execution
4. **Profile tests**: Use profiling tools to identify bottlenecks

## Contributing

### Adding New Tests

1. **Follow naming convention**: Use `test_` prefix for test functions
2. **Use appropriate fixtures**: Leverage existing fixtures
3. **Add proper markers**: Mark tests with appropriate categories
4. **Update documentation**: Update this README if needed

### Test Review

1. **Check coverage**: Ensure new code is covered by tests
2. **Verify assertions**: Ensure assertions are meaningful
3. **Check performance**: Ensure tests run quickly
4. **Review mocking**: Ensure external dependencies are properly mocked

## Resources

- [Pytest Documentation](https://docs.pytest.org/)
- [Pytest-Cov Documentation](https://pytest-cov.readthedocs.io/)
- [Pytest-Xdist Documentation](https://pytest-xdist.readthedocs.io/)
- [Python Testing Best Practices](https://docs.python.org/3/library/unittest.html)
- [FastAPI Testing](https://fastapi.tiangolo.com/tutorial/testing/)
