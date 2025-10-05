# Python Programming Best Practices

## Code Style and Formatting

### PEP 8 Guidelines
Follow Python's official style guide (PEP 8) for consistent code formatting:
- Use 4 spaces for indentation
- Limit lines to 79 characters
- Use meaningful variable and function names
- Add docstrings to functions and classes

### Example of Good Python Code:
```python
def calculate_average(numbers):
    """
    Calculate the average of a list of numbers.
    
    Args:
        numbers (list): List of numeric values
        
    Returns:
        float: The average of the numbers
    """
    if not numbers:
        return 0
    return sum(numbers) / len(numbers)
```

## Error Handling

### Try-Except Blocks
Always handle exceptions gracefully:
```python
try:
    result = risky_operation()
except ValueError as e:
    print(f"Invalid input: {e}")
except FileNotFoundError:
    print("File not found")
finally:
    cleanup_resources()
```

## Data Structures

### Lists vs Tuples
- **Lists**: Mutable, use for collections that change
- **Tuples**: Immutable, use for fixed collections

### Dictionaries
Use dictionaries for key-value mappings:
```python
user_info = {
    'name': 'John Doe',
    'email': 'john@example.com',
    'age': 30
}
```

## Performance Tips

1. Use list comprehensions for simple transformations
2. Avoid global variables
3. Use generators for large datasets
4. Profile your code to identify bottlenecks

## Testing

### Unit Testing
Write tests for your functions:
```python
import unittest

class TestCalculator(unittest.TestCase):
    def test_add(self):
        self.assertEqual(add(2, 3), 5)
        self.assertEqual(add(-1, 1), 0)
```

## Virtual Environments
Always use virtual environments to manage dependencies:
```bash
python -m venv myenv
source myenv/bin/activate  # On Windows: myenv\Scripts\activate
pip install -r requirements.txt
```
