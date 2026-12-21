"""Exercise the installer in an isolated home without changing the user's PATH."""
import contextlib
import importlib.util
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec = importlib.util.spec_from_file_location("installer", Path(__file__).resolve().parents[1]/"install.py")
installer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(installer)
WIN = os.name == "nt"


class InstallerTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(tempfile.TemporaryDirectory(prefix="Trial User "))).resolve()
        self.env = self.root/"venv"
        self.env.mkdir()
        self.marker = self.env/installer.MARKER
        self.marker.touch()
        self.launchers = [self.root/"bin"/(name+".exe" if WIN else name) for name in installer.NAMES]
        self.launchers[0].parent.mkdir()
        for launch in self.launchers:
            launch.write_text("original")
        self.args = ["--root",str(self.root),"--no-path"]
        self.enterContext(patch.dict(os.environ,QUANTLAB1_HOME=str(self.root)))
        self.output = self.enterContext(contextlib.redirect_stdout(io.StringIO()))

    def test_cancel_by_default_or_decline(self):
        with patch.object(installer.subprocess,"run") as run:
            for answers in ([""], ["3"], [EOFError], [KeyboardInterrupt], ["2","n"], ["2",EOFError]):
                with self.subTest(answers=answers), patch("builtins.input",side_effect=answers):
                    self.assertEqual(installer.main(self.args),0)
                    self.assertTrue(self.marker.is_file())
                    self.assertTrue(all(p.read_text()=="original" for p in self.launchers))
            run.assert_not_called()

    def test_update_retries_invalid_choice_and_skips_provider_setup(self):
        scripts = self.env/("Scripts" if WIN else "bin")
        scripts.mkdir()
        (scripts/("python.exe" if WIN else "python")).touch()
        for launch in self.launchers:
            (scripts/launch.name).write_text("new")
        for extra, answers in (([],["oops","1"]),(["--update"],[])):
            with patch("builtins.input",side_effect=answers), patch("sys.stdin.isatty",return_value=False), \
                 patch.object(installer.subprocess,"run") as pip, \
                 patch.object(installer.subprocess,"call",return_value=0) as probe:
                self.assertEqual(installer.main(self.args+extra),0)
                probe.assert_called_once()
                self.assertEqual(probe.call_args.args[0][-1],"import pip")
                pip.assert_called_once()
                self.assertIn("--upgrade",pip.call_args.args[0])
                self.assertTrue(all(p.read_text()!="original" for p in self.launchers))
        self.assertIn("Enter 1 to update",self.output.getvalue())

    def test_confirmed_removal_preserves_user_files(self):
        runtime = self.root/"runtime"/installer.RUNTIME
        interpreter = runtime/"python"/("python.exe" if WIN else "bin/python3")
        interpreter.parent.mkdir(parents=True)
        interpreter.touch()
        keep = ["provider.json","custom_indicators/user.py","reports/result.html",
                "state/paper.json","bin/other","runtime/other/info"]
        for name in keep:
            path = self.root/name
            path.parent.mkdir(parents=True,exist_ok=True)
            path.write_bytes(b"preserve")
        with patch("builtins.input",side_effect=["2","yes"]):
            self.assertEqual(installer.main(self.args),0)
        self.assertFalse(any(p.exists() for p in [self.env,runtime,*self.launchers]))
        for name in keep:
            self.assertEqual((self.root/name).read_bytes(),b"preserve")

    def test_refuse_unknown_environment_and_recognize_legacy_install(self):
        self.marker.unlink()
        (self.env/"pyvenv.cfg").touch()
        with self.assertRaisesRegex(SystemExit,"Cannot verify"):
            installer.main(self.args+["--remove"])
        self.assertTrue(self.env.exists())
        site = self.env/("Lib" if WIN else "lib/python3.11")/"site-packages"
        (site/"quantlab1-1.0.0.dist-info").mkdir(parents=True)
        with patch("builtins.input",side_effect=AssertionError):
            self.assertEqual(installer.main(self.args+["--remove"]),0)
        self.assertFalse(self.env.exists())

    def test_no_install_for_missing_update_or_remove_target(self):
        missing = self.root/"missing"
        for option in ("--update","--remove"):
            with self.assertRaisesRegex(SystemExit,"No managed"):
                installer.main(["--root",str(missing),"--no-path",option])
        self.assertFalse(missing.exists())

    def test_refuse_removal_with_state_in_environment(self):
        with patch.dict(os.environ,QUANTLAB1_HOME=str(self.env/"state")):
            with self.assertRaisesRegex(SystemExit,"QUANTLAB1_HOME"):
                installer.main(self.args+["--remove"])
        self.assertTrue(self.marker.is_file())

    @unittest.skipIf(WIN,"Unix shell profiles only")
    def test_profile_round_trip(self):
        folder = self.root/"bin"
        rc = self.root/".zshrc"
        rc.write_bytes(b"export A=1\n")
        with patch.object(Path,"home",return_value=self.root), patch.dict(os.environ,SHELL="/bin/zsh"):
            installer.change_path(folder)
            installer.change_path(folder)
            self.assertEqual(rc.read_bytes().count(installer.path_block(folder)),1)
            with rc.open("ab") as file:
                file.write(b"export B=2\n")
            installer.change_path(folder,remove=True)
            self.assertEqual(rc.read_bytes(),b"export A=1\nexport B=2\n")
