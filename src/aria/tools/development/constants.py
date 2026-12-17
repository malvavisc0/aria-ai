"""
Constants for Python code execution and validation.

These constants define security limits, restricted builtins, and system
configuration parameters for Python code execution.

For shared timeout constants, import from aria.tools.constants.
"""

# Restricted builtins for safe execution
# These builtins are removed from the execution environment to prevent
# accidental use of one-shot evaluation. This is a convenience guard,
# NOT a security boundary: executed code runs in-process with Aria's
# own privileges and can always re-import the real builtins.
RESTRICTED_BUILTINS = {
    "compile",  # Prevent arbitrary code compilation
    "eval",  # Prevent arbitrary code evaluation
    "exec",  # Prevent arbitrary code execution
}

# Note: imports and file I/O (open) are allowed for flexibility
# Users can import modules and read/write files as needed
