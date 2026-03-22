"""Custom exceptions for medical record tension detector."""


class TensionDetectorError(Exception):
    """Base exception for all tension detector errors."""

    def __init__(self, message: str, details: str | None = None):
        super().__init__(message)
        self.message = message
        self.details = details

    def __str__(self) -> str:
        if self.details:
            return f"{self.message} (details: {self.details})"
        return self.message


class LLMError(TensionDetectorError):
    """Exception raised when LLM-related operations fail.

    This includes API call failures, response parsing errors,
    authentication issues, and quota exceeded errors.
    """

    def __init__(
        self,
        message: str,
        details: str | None = None,
        is_retryable: bool = False,
    ):
        super().__init__(message, details)
        self.is_retryable = is_retryable


class DataLoadError(TensionDetectorError):
    """Exception raised when loading medical record data fails.

    This includes file not found, invalid JSON format,
    and schema validation errors.
    """

    def __init__(self, message: str, details: str | None = None, file_path: str | None = None):
        super().__init__(message, details)
        self.file_path = file_path


class ConfigurationError(TensionDetectorError):
    """Exception raised when configuration is invalid or missing.

    This includes missing required fields, invalid values,
    and file not found errors for config files.
    """

    def __init__(self, message: str, details: str | None = None, config_key: str | None = None):
        super().__init__(message, details)
        self.config_key = config_key


class PipelineError(TensionDetectorError):
    """Exception raised when the analysis pipeline fails.

    This includes extraction failures, contradiction detection errors,
    and timeout errors.
    """

    def __init__(self, message: str, details: str | None = None, step: str | None = None):
        super().__init__(message, details)
        self.step = step


class RuleError(TensionDetectorError):
    """Exception raised when contradiction detection rules are invalid.

    This includes regex compilation errors, missing required fields,
    and invalid rule configurations.
    """

    def __init__(self, message: str, details: str | None = None, rule_id: str | None = None):
        super().__init__(message, details)
        self.rule_id = rule_id
