"""The graphical interface: python -m app [--root FOLDER]"""

import argparse
import sys
import warnings

warnings.filterwarnings("ignore", module="simglucose|gym|pkg_resources")

from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from app import theme  # noqa: E402
from app.store import Store  # noqa: E402
from app.window import MainWindow  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description="The GluKoop interface.")
    parser.add_argument("--root", help="folder with signals/ and models/")
    parser.add_argument("--theme", choices=theme.THEMES, default="blackboard")
    parser.add_argument(
        "--native-frame",
        action="store_true",
        help="use the title bar of the system instead of our own",
    )
    args = parser.parse_args(argv)
    app = QApplication(sys.argv[:1])
    app.setStyle("Fusion")
    theme.use(args.theme, app)
    try:
        window = MainWindow(Store(args.root), args.native_frame)
    except (OSError, ValueError) as error:
        QMessageBox.critical(None, "GluKoop", str(error))
        return 1
    window.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
