"""Update checks are offline. A separate release job installs the actual wheel."""
import contextlib
import hashlib
import io
from pathlib import Path
import subprocess
import tempfile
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

    def test_concise_help_and_full_reference(self):
        summary,full = reference(),reference("all")
        for rows in GROUPS.values():
            for entry in rows:
                self.assertIn(entry.usage,summary)
                self.assertIn(entry.usage,full)
        self.assertLess(len(summary),len(full)/2)
        self.assertNotIn("paste",full.lower())
        self.assertIn("GitHub",reference("up"))
