import sys
from loguru import logger
from pathlib import Path
from datetime import datetime
import shutil


def setup_logger(
    file_name: str = "cta.log",
    stdout_log_level: str = "INFO",
    file_log_level: str = "DEBUG",
) -> None:
    logger.remove()
    logger.add(
        sys.stderr,
        format="<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level> {extra}",
        colorize=True,
        level=stdout_log_level,
    )

    # Create logs directory if it doesn't exist
    log_dir = Path(__file__).parent / "log"
    log_dir.mkdir(exist_ok=True)
    
    # Archive existing log file if it exists
    log_file_path = log_dir / file_name
    if log_file_path.exists():
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        archive_name = f"{file_name.replace('.log', '')}_{timestamp}.log"
        archive_path = log_dir / archive_name
        shutil.move(str(log_file_path), str(archive_path))
        print(f"Archived existing log to: {archive_path}")
    
    print("Logging file", log_file_path)
    logger.add(
        log_file_path,
        rotation="10 MB",
        retention="5 days",
        format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {message} {extra}",
        level=file_log_level,
    )
