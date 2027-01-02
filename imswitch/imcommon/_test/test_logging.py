"""
Unit tests for enhanced logging functionality.
"""

import os
import tempfile
import shutil
import threading
import time

from imswitch.imcommon.model import logging as log, setup_logging, get_log_folder, initLogger


class TestLoggingSetup:
    """Test the logging setup functionality."""

    def setup_method(self):
        """Set up test environment with temporary directory."""
        self.test_dir = tempfile.mkdtemp()
        self.log_folder = os.path.join(self.test_dir, 'logs')

    def teardown_method(self):
        """Clean up test environment."""
        if os.path.exists(self.test_dir):
            shutil.rmtree(self.test_dir)

        # Reset logging handlers
        for handler in log._writer.handlers[:]:
            log._writer.removeHandler(handler)
            handler.close()

    def test_setup_logging_creates_log_folder(self):
        """Test that setup_logging creates the log folder."""
        setup_logging(
            log_level="INFO",
            log_to_file=True,
            log_folder=self.log_folder,
            config_folder=None
        )

        assert os.path.exists(self.log_folder)
        assert os.path.isdir(self.log_folder)

    def test_setup_logging_creates_log_file(self):
        """Test that setup_logging creates a log file."""
        setup_logging(
            log_level="INFO",
            log_to_file=True,
            log_folder=self.log_folder,
            config_folder=None
        )

        # Check that at least one log file was created
        log_files = [f for f in os.listdir(self.log_folder) if f.endswith('.log')]
        assert len(log_files) > 0

        # Check filename format
        log_file = log_files[0]
        assert log_file.startswith('imswitch_')
        assert log_file.endswith('.log')

    def test_who_logs_does_not_wait_for_the_disk(self, monkeypatch):
        """The thread that reads the board's lines logs them: a camera was triggered 2.4 s late while
        the SD card was busy."""
        setup_logging(log_folder=self.log_folder)
        disk, flush = threading.Event(), log._file_handler.flush
        monkeypatch.setattr(log._file_handler, "flush", lambda: (disk.wait(10), flush()))
        logger, places = initLogger("test"), [1, 2]
        began = time.monotonic()
        logger.info("at %s", places)
        places.append(3)
        try:
            raise ValueError("no light")
        except ValueError:
            logger.error("failed", exc_info=True)
        assert time.monotonic() - began < 1
        disk.set()
        while "ValueError: no light" not in (text := open(log._file_handler.baseFilename).read()):
            assert time.monotonic() - began < 5, text
            time.sleep(0.01)
        assert "[test] at [1, 2]\n" in text and "[test] failed\nTraceback" in text

    def test_get_log_folder(self):
        """Test get_log_folder function."""
        log_folder = get_log_folder(config_folder=self.test_dir)
        expected = os.path.join(self.test_dir, 'logs')
        assert log_folder == expected


class TestLoggerAdapter:
    """Test the LoggerAdapter functionality."""

    def test_init_logger_basic(self):
        """Test basic logger initialization."""
        logger = initLogger('test_component')
        assert logger is not None

    def test_init_logger_with_instance_name(self):
        """Test logger initialization with instance name."""
        logger = initLogger('test_component', instanceName='instance1')
        assert logger is not None

    def test_logger_messages(self):
        """Test that logger can log messages at different levels."""
        logger = initLogger('test_messages')

        # These should not raise exceptions
        logger.debug("Debug message")
        logger.info("Info message")
        logger.warning("Warning message")
        logger.error("Error message")
