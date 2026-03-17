"""
Custom exceptions for the Inference API to provide granular error reporting.
"""

class ISAAPException(Exception):
    """Base exception for all application-specific errors."""
    def __init__(self, message: str, status_code: int = 500):
        self.message = message
        self.status_code = status_code
        super().__init__(self.message)

class DataValidationError(ISAAPException):
    """Raised when input data format or content is invalid."""
    def __init__(self, message: str):
        super().__init__(message, status_code=400)

class ModelTrainingError(ISAAPException):
    """Raised when model training mechanism fails."""
    def __init__(self, message: str):
        super().__init__(message, status_code=500)

class ModelInferenceError(ISAAPException):
    """Raised when model inference mechanics fail."""
    def __init__(self, message: str):
        super().__init__(message, status_code=500)

class ResourceNotFoundError(ISAAPException):
    """Raised when a required resource (like a model file) is not found."""
    def __init__(self, message: str):
        super().__init__(message, status_code=404)
