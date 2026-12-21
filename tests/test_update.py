"""Update checks are offline. A separate release job installs the actual wheel."""
import contextlib
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile
import threading
import unittest
from unittest.mock import Mock, patch

import requests

from quantlab1 import updater, Lab
from quantlab1.arguments import Problem
from quantlab1.commands import GROUPS, reference
from quantlab1.shell import main, Shell


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.home = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.out = self.enterContext(contextlib.redirect_stdout(io.StringIO()))
        self.err = self.enterContext(contextlib.redirect_stderr(io.StringIO()))
        self.current = self.enterContext(patch.object(updater,"installed_version",return_value="1.9.0"))
        self.pip = self.enterContext(patch.object(updater.subprocess,"run"))
        self.get = self.enterContext(patch.object(updater.requests,"get"))
        self.name = "quantlab1-1.10.0-py3-none-any.whl"
        self.data = b"wheel test fixture"
        self.asset = dict(name=self.name,digest="sha256:"+hashlib.sha256(self.data).hexdigest(),
                          browser_download_url=updater.RELEASES+"/download/v1.10.0/"+self.name)
        self.release = dict(tag_name="v1.10.0",draft=False,prerelease=False,assets=[self.asset])
        self.api = Mock()
        self.api.json.return_value = self.release
        self.get.side_effect = [self.api,Mock(content=self.data)]

    def test_upgrade_installs_verified_local_wheel_and_cleans_up(self):
        self.current.side_effect = ["1.9.0","1.10.0"]
        def check(args,cwd,check):
            self.assertTrue(check)
            self.assertEqual(args[:5],[updater.sys.executable,"-I","-m","pip","install"])
            self.assertEqual(Path(args[-1]),Path(cwd)/self.name)
            self.assertEqual(Path(args[-1]).read_bytes(),self.data)
        self.pip.side_effect = check
        self.assertEqual(main(["update"]),0)
        self.pip.assert_called_once()
        self.assertFalse(Path(self.pip.call_args.kwargs["cwd"]).exists())
        self.assertEqual([c.args[0] for c in self.get.call_args_list],
                         [updater.LATEST,self.asset["browser_download_url"]])
        self.assertIn("Installed QuantLab 1.10.0",self.out.getvalue())

    def test_current_or_ahead_never_downloads(self):
        self.get.side_effect = [self.api,self.api]
        self.current.side_effect = ["1.10.0","2.0.0"]
        shell = Shell(Lab(self.home),batch=True)
        shell.execute("update; up")
        self.assertEqual(self.out.getvalue().count("up to date"),2)
        self.pip.assert_not_called()

    def test_reject_untrusted_or_incomplete_releases(self):
        for changes in (dict(draft=True),dict(prerelease=True),dict(tag_name="v1.10.0-rc"),
                        dict(tag_name="v../../other"),dict(assets=[]),dict(assets=[{}]),
                        dict(assets=[dict(self.asset,browser_download_url="https://invalid.test")]),
                        dict(assets=[dict(self.asset,digest=None)])):
            with self.subTest(changes=changes):
                self.get.side_effect = [self.api]
                self.api.json.return_value = dict(self.release,**changes)
                with self.assertRaises(Problem):
                    updater.update()
        self.pip.assert_not_called()

    def test_checksum_failure(self):
        self.get.side_effect = [self.api,Mock(content=b"truncated")]
        self.assertEqual(main(["update"]),1)
        self.assertIn("checksum mismatch",self.err.getvalue())
        self.pip.assert_not_called()

    def test_network_error_or_rate_limit(self):
        for error in (requests.Timeout(),requests.HTTPError(response=Mock(status_code=403))):
            self.get.side_effect = error
            with self.assertRaisesRegex(Problem,"GitHub"):
                updater.update()
        self.pip.assert_not_called()

    def test_failed_install_does_not_report_success(self):
        self.pip.side_effect = subprocess.CalledProcessError(1,"pip")
        self.assertEqual(main(["-b","-H",str(self.home),"-c","up"]),1)
        self.assertIn("update failed",self.err.getvalue())
        self.assertNotIn("Installed QuantLab",self.out.getvalue())

    def test_busy_native_library_prevents_install(self):
        with patch("core.indicators._engine.release_for_update",return_value=False):
            with self.assertRaisesRegex(Problem,"busy"):
                updater.update()
        self.pip.assert_not_called()

    def test_no_extra_args(self):
        self.assertEqual(main(["-b","-H",str(self.home),"-c","update url"]),1)
        self.get.assert_not_called()

    def test_installer_menu_and_shell_setting(self):
        self.assertEqual(updater.preference(self.home),"off")
        with patch("builtins.input",side_effect=["bad","2"]):
            self.assertEqual(main(["-H",str(self.home),"--updates","ask"]),0)
        self.assertEqual(updater.preference(self.home),"notify")
        shell = Shell(Lab(self.home),batch=True)
        shell.execute("ua auto; updates")
        self.assertEqual(updater.preference(self.home),"auto")
        for answer in ("",EOFError,KeyboardInterrupt):
            with patch("builtins.input",side_effect=[answer]):
                updater.configure(self.home,"ask")
            self.assertEqual(updater.preference(self.home),"auto")
        shell.execute("updates off")
        self.assertEqual(updater.preference(self.home),"off")
        self.assertEqual(main(["-H",str(self.home),"-b","-c","updates maybe"]),1)
        self.assertIn("updates notify",self.err.getvalue())
        self.get.assert_not_called()

    def test_off_and_broken_setting_are_local_only(self):
        for state in ("{}", "invalid", '["auto"]', '{"mode":"bad"}', '{"mode":"off"}'):
            (self.home/"updates.json").write_text(state)
            check = updater.StartupCheck(self.home)
            self.assertIsNone(check.thread)
            self.assertFalse(check.install())
            self.assertEqual(check.notice(),"")
        self.get.assert_not_called()

    def test_notifications_only_fetch_metadata(self):
        updater.configure(self.home,"notify")
        check = updater.StartupCheck(self.home)
        check.thread.join(2)
        self.assertFalse(check.install())
        self.assertIn("1.10.0",check.notice())
        self.get.assert_called_once()
        self.pip.assert_not_called()

    def test_startup_installs_and_restarts_once(self):
        updater.configure(self.home,"auto")
        self.current.side_effect = ["1.9.0","1.9.0","1.10.0"]
        with patch("sys.stdin.isatty",return_value=True),patch.object(self.out,"isatty",return_value=True), \
             patch.object(Shell,"interact") as interact,patch.object(subprocess,"call",return_value=0) as launch:
            self.assertEqual(main(["-H",str(self.home)]),0)
            launch.assert_called_once()
            self.assertEqual(launch.call_args.args[0][-3:],["--no-update","--home",str(self.home.resolve())])
            interact.assert_not_called()
        self.pip.assert_called_once()
        self.assertEqual(self.get.call_count,2)

    def test_no_install_after_timeout(self):
        updater.configure(self.home,"auto")
        gate = threading.Event()
        def slow(*args,**kwargs):
            gate.wait(5)
            return self.api
        self.get.side_effect = slow
        check = updater.StartupCheck(self.home)
        try:
            self.assertFalse(check.install(timeout=0))
        finally:
            gate.set()
            check.thread.join(2)
        self.assertIn("1.10.0",check.notice())
        self.pip.assert_not_called()

    def test_auto_failure_does_not_prevent_startup(self):
        updater.configure(self.home,"auto")
        for failure in (requests.Timeout(),requests.ConnectionError(),Mock(json=lambda: {})):
            self.get.side_effect = [failure]
            check = updater.StartupCheck(self.home)
            self.assertFalse(check.install())
            self.assertEqual(check.notice(),"")
        self.get.side_effect = [self.api,Mock(content=b"corrupt")]
        self.assertFalse(updater.StartupCheck(self.home).install())
        self.assertIn("checksum mismatch",self.err.getvalue())
        self.pip.assert_not_called()

    def test_auto_latest_or_newer(self):
        updater.configure(self.home,"auto")
        self.get.side_effect = [self.api,self.api]
        for version in ("1.10.0","2.0.0"):
            self.current.return_value = version
            check = updater.StartupCheck(self.home)
            self.assertFalse(check.install())
            self.assertEqual(check.notice(),"")
        self.pip.assert_not_called()

    def test_skip_scripts_and_noninteractive(self):
        updater.configure(self.home,"auto")
        script = self.home/"demo.ql1"
        script.write_text("m")
        with patch.object(Shell,"interact"),patch("sys.stdin.isatty",return_value=True), \
             patch.object(self.out,"isatty",return_value=True),patch.object(updater,"StartupCheck") as start:
            for args in (["-b"],["--no-update"],["-c","m"],[str(script)],["--updates","auto"]):
                self.assertEqual(main(["-H",str(self.home),*args]),0)
            with patch("sys.stdin.isatty",return_value=False):
                self.assertEqual(main(["-H",str(self.home)]),0)
            start.assert_not_called()
        self.get.assert_not_called()

    def test_concise_help_and_full_reference(self):
        summary,full = reference(),reference("all")
        for rows in GROUPS.values():
            for entry in rows:
                self.assertIn(entry.usage,summary)
                self.assertIn(entry.usage,full)
        self.assertLess(len(summary),len(full)/2)
        self.assertNotIn("paste",full.lower())
        self.assertIn("GitHub",reference("up"))
