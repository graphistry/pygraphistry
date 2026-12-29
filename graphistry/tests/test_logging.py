"""Tests for logging behavior across the graphistry package"""
import logging
import os
import sys
import unittest
from io import StringIO
from unittest import mock


class TestLogging(unittest.TestCase):
    """Test that graphistry's logging doesn't interfere with user logging configurations"""

    def test_external_logger_configuration_preserved(self):
        """Regression test for issue #660: graphistry should not modify external loggers"""
        # Set up a logger with custom configuration before importing graphistry
        external_logger = logging.getLogger("user_application")
        handler = logging.StreamHandler()
        original_terminator = handler.terminator
        formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
        handler.setFormatter(formatter)
        external_logger.addHandler(handler)

        # Import graphistry (which loads various modules with custom logging)
        import graphistry

        # Verify the external logger configuration is unchanged
        self.assertEqual(handler.terminator, original_terminator,
                        "graphistry import modified external handler terminator")
        self.assertEqual(logging.StreamHandler.terminator, '\n',
                        "graphistry import modified global StreamHandler default")

        # Verify external logger still works as expected
        capture = StringIO()
        test_handler = logging.StreamHandler(capture)
        test_logger = logging.getLogger("test_logger")
        test_logger.addHandler(test_handler)
        test_logger.setLevel(logging.INFO)

        test_logger.info("Line 1")
        test_logger.info("Line 2")

        output = capture.getvalue()
        self.assertEqual(output, "Line 1\nLine 2\n",
                        "Logger output should have newlines between messages")


class TestLogLevelEnv(unittest.TestCase):
    """setup_logger must tolerate any-case LOG_LEVEL env values.

    logging.Logger.setLevel() only accepts uppercase level names or ints, so a common
    lowercase value like LOG_LEVEL=info used to raise 'ValueError: Unknown level: info'
    at import time. setup_logger now upper-cases the env value before use.
    """

    def setUp(self):
        # Save original root logger handlers for proper test isolation
        self.root_logger = logging.getLogger()
        self.original_handlers = list(self.root_logger.handlers)

    def tearDown(self):
        # Restore original root logger handlers
        self.root_logger.handlers[:] = self.original_handlers

    def test_log_level_env_is_case_insensitive(self):
        from graphistry.util import setup_logger
        cases = [
            ("info", logging.INFO),
            ("INFO", logging.INFO),
            ("debug", logging.DEBUG),
            ("Warning", logging.WARNING),
            ("error", logging.ERROR),
            ("trace", logging.DEBUG),  # TRACE alias -> DEBUG
            ("TRACE", logging.DEBUG),
        ]
        for env_val, expected in cases:
            # Test legacy LOG_LEVEL behavior - ensure GRAPHISTRY_LOG_LEVEL is not set
            with mock.patch.dict(os.environ, {"LOG_LEVEL": env_val, "GRAPHISTRY_LOG_LEVEL": ""}, clear=False):
                logger_name = f"test_loglevel_{env_val}"
                logger = logging.getLogger(logger_name)
                original_handlers = list(logger.handlers)
                original_level = logger.level
                original_propagate = logger.propagate
                try:
                    logger = setup_logger(logger_name, verbose=None)
                    self.assertEqual(
                        logger.level, expected,
                        f"LOG_LEVEL={env_val!r} should set level {expected}, got {logger.level}",
                    )
                finally:
                    # Restore named logger state
                    logger.handlers[:] = original_handlers
                    logger.setLevel(original_level)
                    logger.propagate = original_propagate


class TestGraphistryLogLevelEnv(unittest.TestCase):
    """Tests for GRAPHISTRY_LOG_LEVEL environment variable support."""

    def setUp(self):
        # Save original root logger handlers for proper test isolation
        self.root_logger = logging.getLogger()
        self.original_handlers = list(self.root_logger.handlers)

    def tearDown(self):
        # Restore original root logger handlers
        self.root_logger.handlers[:] = self.original_handlers

    def test_graphistry_log_level_is_case_insensitive(self):
        """GRAPHISTRY_LOG_LEVEL values should be case-insensitive."""
        from graphistry.util import setup_logger
        cases = [
            ("info", logging.INFO),
            ("INFO", logging.INFO),
            ("debug", logging.DEBUG),
            ("Debug", logging.DEBUG),
            ("warning", logging.WARNING),
            ("error", logging.ERROR),
            ("trace", logging.DEBUG),  # TRACE alias -> DEBUG
            ("TRACE", logging.DEBUG),
        ]
        for env_val, expected in cases:
            # Test GRAPHISTRY_LOG_LEVEL with LOG_LEVEL not set
            with mock.patch.dict(os.environ, {"GRAPHISTRY_LOG_LEVEL": env_val, "LOG_LEVEL": ""}, clear=False):
                logger_name = f"test_graphistry_loglevel_{env_val}"
                logger = logging.getLogger(logger_name)
                original_handlers = list(logger.handlers)
                original_level = logger.level
                original_propagate = logger.propagate
                try:
                    logger = setup_logger(logger_name, verbose=None)
                    self.assertEqual(
                        logger.level, expected,
                        f"GRAPHISTRY_LOG_LEVEL={env_val!r} should set level {expected}, got {logger.level}",
                    )
                finally:
                    # Restore named logger state
                    logger.handlers[:] = original_handlers
                    logger.setLevel(original_level)
                    logger.propagate = original_propagate

    def test_graphistry_log_level_precedence_over_log_level(self):
        """GRAPHISTRY_LOG_LEVEL should take precedence over LOG_LEVEL."""
        from graphistry.util import setup_logger
        logger_name = "test_precedence_graphistry_over_log"
        logger = logging.getLogger(logger_name)
        original_handlers = list(logger.handlers)
        original_level = logger.level
        original_propagate = logger.propagate
        try:
            with mock.patch.dict(os.environ, {
                "LOG_LEVEL": "ERROR",
                "GRAPHISTRY_LOG_LEVEL": "DEBUG"
            }, clear=False):
                logger = setup_logger(logger_name, verbose=None)
                self.assertEqual(
                    logger.level, logging.DEBUG,
                    "When both set, GRAPHISTRY_LOG_LEVEL should take precedence over LOG_LEVEL",
                )
        finally:
            # Restore named logger state
            logger.handlers[:] = original_handlers
            logger.setLevel(original_level)
            logger.propagate = original_propagate

    def test_log_level_used_when_graphistry_not_set(self):
        """LOG_LEVEL should be used when GRAPHISTRY_LOG_LEVEL is not set."""
        from graphistry.util import setup_logger
        logger_name = "test_log_level_fallback"
        logger = logging.getLogger(logger_name)
        original_handlers = list(logger.handlers)
        original_level = logger.level
        original_propagate = logger.propagate
        try:
            # Test LOG_LEVEL fallback with GRAPHISTRY_LOG_LEVEL not set
            with mock.patch.dict(os.environ, {
                "LOG_LEVEL": "WARNING",
                "GRAPHISTRY_LOG_LEVEL": ""
            }, clear=False):
                logger = setup_logger(logger_name, verbose=None)
                self.assertEqual(
                    logger.level, logging.WARNING,
                    "LOG_LEVEL should be used when GRAPHISTRY_LOG_LEVEL is not set",
                )
        finally:
            # Restore named logger state
            logger.handlers[:] = original_handlers
            logger.setLevel(original_level)
            logger.propagate = original_propagate

    def test_explicit_verbose_takes_precedence_over_both_envs(self):
        """Explicit verbose argument should take precedence over environment variables."""
        from graphistry.util import setup_logger
        logger_name = "test_verbose_true_precedence"
        logger = logging.getLogger(logger_name)
        original_handlers = list(logger.handlers)
        original_level = logger.level
        original_propagate = logger.propagate
        try:
            with mock.patch.dict(os.environ, {
                "LOG_LEVEL": "DEBUG",
                "GRAPHISTRY_LOG_LEVEL": "INFO"
            }, clear=False):
                # verbose=True should force DEBUG
                logger = setup_logger(logger_name, verbose=True)
                self.assertEqual(
                    logger.level, logging.DEBUG,
                    "verbose=True should take precedence over env vars",
                )
        finally:
            # Restore named logger state
            logger.handlers[:] = original_handlers
            logger.setLevel(original_level)
            logger.propagate = original_propagate

        logger_name = "test_verbose_false_precedence"
        logger = logging.getLogger(logger_name)
        original_handlers = list(logger.handlers)
        original_level = logger.level
        original_propagate = logger.propagate
        try:
            with mock.patch.dict(os.environ, {
                "LOG_LEVEL": "DEBUG",
                "GRAPHISTRY_LOG_LEVEL": "INFO"
            }, clear=False):
                # verbose=False should force ERROR
                logger = setup_logger(logger_name, verbose=False)
                self.assertEqual(
                    logger.level, logging.ERROR,
                    "verbose=False should take precedence over env vars",
                )
        finally:
            # Restore named logger state
            logger.handlers[:] = original_handlers
            logger.setLevel(original_level)
            logger.propagate = original_propagate


class TestLoggerDefaultBehavior(unittest.TestCase):
    """Tests for logger default behavior when no env vars are set."""

    def setUp(self):
        # Save original root logger handlers for proper test isolation
        self.root_logger = logging.getLogger()
        self.original_handlers = list(self.root_logger.handlers)

    def tearDown(self):
        # Restore original root logger handlers
        self.root_logger.handlers[:] = self.original_handlers

    def test_default_with_verbose_none_no_env_vars(self):
        """When verbose=None and no env vars, logger keeps default level (NOTSET/0)."""
        from graphistry.util import setup_logger
        logger_name = "test_default_no_env"
        logger = logging.getLogger(logger_name)
        original_handlers = list(logger.handlers)
        original_level = logger.level
        original_propagate = logger.propagate
        try:
            # Ensure no logging environment variables are set for this test
            with mock.patch.dict(os.environ, {"LOG_LEVEL": "", "GRAPHISTRY_LOG_LEVEL": ""}, clear=False):
                logger = setup_logger(logger_name, verbose=None)
                # Logger default level is NOTSET (0), which means it delegates to parent
                self.assertEqual(
                    logger.level, logging.NOTSET,
                    "When verbose=None and no env vars, logger should keep default level NOTSET",
                )
        finally:
            # Restore named logger state
            logger.handlers[:] = original_handlers
            logger.setLevel(original_level)
            logger.propagate = original_propagate

    def test_handler_not_added_when_no_level_specified(self):
        """Handler should not be added when no level is specified via env or verbose."""
        from graphistry.util import setup_logger
        logger_name = "test_no_handler_no_level"
        logger = logging.getLogger(logger_name)
        original_handlers = list(logger.handlers)
        original_level = logger.level
        original_propagate = logger.propagate
        try:
            # Ensure no logging environment variables are set for this test
            with mock.patch.dict(os.environ, {"LOG_LEVEL": "", "GRAPHISTRY_LOG_LEVEL": ""}, clear=False):
                logger = setup_logger(logger_name, verbose=None)
                # Handler should not be added if no level was explicitly set
                # (no LOG_LEVEL or GRAPHISTRY_LOG_LEVEL, and verbose is None)
                self.assertEqual(
                    logger.handlers,
                    original_handlers,
                    "No handler should be added when no level is specified",
                )
        finally:
            # Restore named logger state
            logger.handlers[:] = original_handlers
            logger.setLevel(original_level)
            logger.propagate = original_propagate


class TestRepeatedInitialization(unittest.TestCase):
    """Tests for repeated setup_logger calls and handler attachment prevention."""

    def setUp(self):
        # Save original root logger handlers for proper test isolation
        self.root_logger = logging.getLogger()
        self.original_handlers = list(self.root_logger.handlers)

    def tearDown(self):
        # Restore original root logger handlers
        self.root_logger.handlers[:] = self.original_handlers
        # Note: Named logger state is restored in each test's finally block
        # to preserve proper save/restore semantics with try/finally blocks
        # in test methods. Do not close handlers here because:
        # 1. get_handler() uses @lru_cache and handlers may be shared across loggers
        # 2. Individual tests already restore named logger state properly

    def test_handler_not_duplicated_on_repeated_init(self):
        """Repeated setup_logger calls should not add duplicate handlers."""
        from graphistry.util import setup_logger

        logger_name = "test_repeated_init"
        logger = logging.getLogger(logger_name)
        # Save original state
        original_handlers = list(logger.handlers)
        original_level = logger.level
        original_propagate = logger.propagate

        try:
            # Use a fresh environment for this test with LOG_LEVEL set
            with mock.patch.dict(os.environ, {"LOG_LEVEL": "DEBUG", "GRAPHISTRY_LOG_LEVEL": ""}, clear=False):
                # Clear any existing handlers from the root logger to allow this test to add one
                self.root_logger.handlers[:] = []

                logger = setup_logger(logger_name, verbose=None)
                first_handler_count = len(logger.handlers)
                self.assertGreater(first_handler_count, 0, "Handler should be added on first init")

                # Call setup_logger again for the same logger
                # This should NOT add another handler due to the check `not logger.handlers`
                logger = setup_logger(logger_name, verbose=None)
                second_handler_count = len(logger.handlers)

                self.assertEqual(
                    first_handler_count, second_handler_count,
                    f"Repeated init should not add duplicate handlers: {first_handler_count} vs {second_handler_count}",
                )
        finally:
            # Restore named logger state
            logger.handlers[:] = original_handlers
            logger.setLevel(original_level)
            logger.propagate = original_propagate

    def test_different_loggers_get_handlers(self):
        """Different loggers each get their own handler when called in sequence with env level set."""
        from graphistry.util import setup_logger

        logger_name1 = "test_unique_logger_1"
        logger_name2 = "test_unique_logger_2"
        logger1 = logging.getLogger(logger_name1)
        logger2 = logging.getLogger(logger_name2)
        # Save original state
        original_handlers1 = list(logger1.handlers)
        original_handlers2 = list(logger2.handlers)
        original_level1 = logger1.level
        original_level2 = logger2.level
        original_propagate1 = logger1.propagate
        original_propagate2 = logger2.propagate

        try:
            # Use a fresh environment for this test with LOG_LEVEL set
            with mock.patch.dict(os.environ, {"LOG_LEVEL": "DEBUG", "GRAPHISTRY_LOG_LEVEL": ""}, clear=False):
                # Clear any existing handlers from the root logger to allow handlers to be added
                self.root_logger.handlers[:] = []

                logger1 = setup_logger(logger_name1, verbose=None)
                logger2 = setup_logger(logger_name2, verbose=None)

                # Both loggers get handlers when root is empty
                # (the check `not logging.getLogger().handlers` allows this since root is empty)
                self.assertGreater(len(logger1.handlers), 0, "Logger1 should have handlers")
                self.assertGreater(len(logger2.handlers), 0, "Logger2 should have handlers")

                # The handler is cached (same instance returned by get_handler)
                # This is expected behavior - handlers are shared via caching
                handler1 = logger1.handlers[0]
                handler2 = logger2.handlers[0]
                self.assertIs(
                    handler1, handler2,
                    "Both loggers should share the same cached handler instance"
                )
        finally:
            # Restore named logger state
            logger1.handlers[:] = original_handlers1
            logger1.setLevel(original_level1)
            logger1.propagate = original_propagate1
            logger2.handlers[:] = original_handlers2
            logger2.setLevel(original_level2)
            logger2.propagate = original_propagate2

    def test_parent_child_logger_no_duplicate_handler(self):
        """Regression test for issue #366: parent-child logger handler duplication.

        Tests that setup_logger('graphistry') followed by
        setup_logger('graphistry.example') does not cause the child to
        attach a duplicate handler when the parent already has one.

        The fix changed the guard from `not logger.handlers` (which only
        inspects the logger's own handlers) to `not logger.hasHandlers()`
        (which also walks the logger hierarchy and finds the parent's
        handler), so a child logger no longer attaches a handler already
        provided by an ancestor.

        Key behaviors verified:
        1. Parent logger receives its handler.
        2. Child logger does NOT attach a duplicate handler.
        3. Log message from the child appears exactly once in captured output.
        4. Root logger handlers unchanged (setup_logger requires root to be empty).
        5. All logger state (root, parent, child) restored to original values.
        6. Shared cached handler is not closed.
        """
        from graphistry.util import setup_logger, get_handler

        marker = "PROBE_RECORD_2026_12_28_UNIQUE"

        # --- Save original logger state ---
        root_logger = logging.getLogger()
        original_root_handlers = list(root_logger.handlers)

        parent_logger = logging.getLogger("graphistry")
        original_parent_handlers = list(parent_logger.handlers)
        original_parent_level = parent_logger.level
        original_parent_propagate = parent_logger.propagate

        child_logger = logging.getLogger("graphistry.example")
        original_child_handlers = list(child_logger.handlers)
        original_child_level = child_logger.level
        original_child_propagate = child_logger.propagate

        # Clear existing handlers to isolate this regression test.
        parent_logger.handlers[:] = []
        child_logger.handlers[:] = []

        try:
            with mock.patch.dict(
                os.environ, {"LOG_LEVEL": "DEBUG", "GRAPHISTRY_LOG_LEVEL": ""},
                clear=False,
            ):
                # Clear root handlers so setup_logger can add a handler to the parent.
                # setup_logger only adds a handler when root has none.
                root_logger.handlers[:] = []

                # 1. Parent logger receives its handler
                parent_logger = setup_logger("graphistry", verbose=None)
                self.assertGreater(
                    len(parent_logger.handlers),
                    0,
                    "Parent logger should have a handler after setup_logger",
                )
                cached_handler = get_handler(short=False)
                self.assertIs(
                    parent_logger.handlers[0], cached_handler,
                    "Parent logger should use the cached handler instance",
                )

                # 2. Child logger does NOT attach a duplicate handler
                child_logger = setup_logger("graphistry.example", verbose=None)
                self.assertEqual(
                    len(child_logger.handlers),
                    0,
                    "Child logger should not have handlers of its own when "
                    "its parent already has one (hasHandlers() walks ancestors)",
                )

                # 3. Log message from the child appears exactly once in output.
                # Capture output from both the cached handler (parent) and any
                # handler the child might try to attach. We temporarily redirect
                # the cached handler's stream to a StringIO.
                original_cached_stream = cached_handler.stream
                capture = StringIO()
                try:
                    cached_handler.setStream(capture)
                    # Clear parent's handlers so only the capture handler receives
                    # the log record, then emit from child to verify exactly-once.
                    parent_logger.handlers[:] = [cached_handler]
                    try:
                        child_logger.info(marker)
                    finally:
                        parent_logger.handlers[:] = [cached_handler]
                finally:
                    # Restore cached handler's original stream
                    cached_handler.setStream(original_cached_stream)

                output = capture.getvalue()
                self.assertEqual(
                    output.count(marker),
                    1,
                    f"Marker '{marker}' should appear exactly once in output, "
                    f"but appeared {output.count(marker)} times. Output was: {output!r}",
                )

                # Verify child has no directly attached handlers
                self.assertEqual(
                    len(child_logger.handlers),
                    0,
                    "Child logger should have no directly attached handlers",
                )

                # 4. Root logger handlers unchanged (still empty, as required)
                self.assertEqual(
                    len(root_logger.handlers),
                    0,
                    "Root logger should remain without handlers (required by setup_logger)",
                )

        finally:
            # Restore child logger state
            child_logger.handlers[:] = original_child_handlers
            child_logger.setLevel(original_child_level)
            child_logger.propagate = original_child_propagate

            # Restore parent logger state
            parent_logger.handlers[:] = original_parent_handlers
            parent_logger.setLevel(original_parent_level)
            parent_logger.propagate = original_parent_propagate

            # Restore root logger handlers
            root_logger.handlers[:] = original_root_handlers


if __name__ == "__main__":
    unittest.main()
