"""Regression for the GPU Lab collector, including a real temporary dpkg database."""
import subprocess
import shutil
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
import preflight as p
from test_preflight import MATRIX, PROFILE, REL
PACKAGES=REL["runtime"]["packages"]
NAMES=list(PACKAGES)
def simulated(missing=(),fault=None):
    def run(argv,**kwargs):
        if str(argv[0]).rsplit("/",1)[-1] != "dpkg-query":
            return subprocess.CompletedProcess(argv,1,b"",b"mock unavailable")
        req=[x for x in argv[1:] if x in PACKAGES]
        if not req: raise AssertionError("query must specify package names")
        assert "${db:Status-Status}" in argv[2]
        rows=[f"{n}\t{PACKAGES[n]}\tinstalled\n" for n in req if n not in missing]
        rc=int(any(n in missing for n in req))
        stdout="".join(rows).encode()
        if fault: rc,stdout=fault(req,rc,stdout)
        return subprocess.CompletedProcess(argv,rc,stdout,b"mock diagnostics")
    return run
def collect(missing=(),fault=None):
    with patch.object(p.subprocess,"run",side_effect=simulated(missing,fault)):
        return p.collect(MATRIX,PROFILE,"/tmp")
class DpkgPublic(unittest.TestCase):
    def test_complete(self):
        raw=collect()
        self.assertEqual(raw["runtime"]["packages"],PACKAGES)
        self.assertEqual(raw["dpkg_missing_packages"],[])
        self.assertNotIn("dpkg_query",raw["errors"])
        self.assertEqual(p.parse_pairs(raw["dpkg_query"]),PACKAGES)
    def test_partial(self):
        absent=NAMES[2]
        raw=collect([absent])
        found={k:v for k,v in PACKAGES.items() if k!=absent}
        self.assertEqual(raw["runtime"]["packages"],found)
        self.assertEqual(raw["dpkg_missing_packages"],[absent])
        self.assertIn("dpkg_query",raw["errors"])
        self.assertEqual(p.parse_pairs(raw["dpkg_query"]),found)


from test_preflight import actual, check

class DpkgHidden(unittest.TestCase):
    def test_all_missing(self):
        r=collect(NAMES)
        self.assertEqual(r["runtime"]["packages"],{})
        self.assertEqual(r["dpkg_missing_packages"],sorted(NAMES))
        self.assertIn("dpkg_query",r["errors"])
    def test_two_missing(self):
        missing=[NAMES[-1],NAMES[0]]
        r=collect(missing)
        self.assertEqual(r["runtime"]["packages"],{k:v for k,v in PACKAGES.items() if k not in missing})
        self.assertEqual(r["dpkg_missing_packages"],sorted(missing))
    def test_nonzero_full_never_complete(self):
        r=collect(fault=lambda req,rc,data:(1,data))
        self.assertNotEqual(r["runtime"]["packages"],PACKAGES)
        self.assertTrue(r["dpkg_missing_packages"])
        self.assertIn("dpkg_query",r["errors"])
    def test_invalid_utf8(self):
        r=collect(fault=lambda req,rc,data:(0,data+b'\xff'))
        self.assertNotEqual(r["runtime"]["packages"],PACKAGES)
        self.assertTrue(r["dpkg_missing_packages"])
    def test_duplicate_rows(self):
        r=collect(fault=lambda req,rc,data:(0,data+data))
        self.assertNotEqual(r["runtime"]["packages"],PACKAGES)
        self.assertIn("dpkg_query",r["errors"])
    def test_unrequested_not_reported(self):
        r=collect(fault=lambda req,rc,data:(0,data+b"unrequested=1\n"))
        self.assertNotIn("unrequested",r["runtime"]["packages"])
        self.assertNotIn("unrequested",r["dpkg_query"] or "")
    def test_oversized_output(self):
        r=collect(fault=lambda req,rc,data:(0,data+b"x"* (p.LIMIT+1)))
        self.assertNotEqual(r["runtime"]["packages"],PACKAGES)
        self.assertIn("dpkg_query",r["errors"])
    def test_missing_diagnostics_sort(self):
        r=collect([NAMES[-1],NAMES[1],NAMES[0]])
        self.assertEqual(r["dpkg_missing_packages"],sorted(set([NAMES[-1],NAMES[1],NAMES[0]])))
    def test_other_command_failure(self):
        err={}
        with patch.object(p.subprocess,"run",return_value=subprocess.CompletedProcess(["mock"],1,b"partial",b"err")):
            self.assertIsNone(p.command(["mock"],err,"mock"))
        self.assertIn("mock",err)
    def test_partial_cannot_approve_actual(self):
        r=collect([NAMES[-1]])
        ev=actual()
        ev["local_observation"]["dpkg_query"]=r["dpkg_query"]
        ev["local_observation"]["runtime"]["packages"]=r["runtime"]["packages"]
        result=check("actual",ev)
        self.assertFalse(result["checks_match"])
        self.assertFalse(result["live_execution_authorized"])

    def test_removed_and_half_configured_packages(self):
        def fault(req,rc,data):
            if req==[NAMES[0]]:
                data=data.replace(b"installed",b"config-files")
            if req==[NAMES[1]]:
                data=data.replace(b"installed",b"half-configured")
            return rc,data
        r=collect(fault=fault)
        self.assertEqual(r["dpkg_missing_packages"],sorted(NAMES[:2]))
        self.assertEqual(r["dpkg_package_errors"],{n:"not_installed" for n in NAMES[:2]})

    def test_timeout_stops_queries_and_preserves_prior_evidence(self):
        calls=[]
        def run(argv,**kwargs):
            if argv[0]=="dpkg-query":
                calls.append((argv[-1],kwargs["timeout"]))
                if argv[-1]==NAMES[1]:
                    raise subprocess.TimeoutExpired(argv,kwargs["timeout"])
            return simulated()(argv,**kwargs)
        with patch.object(p.subprocess,"run",side_effect=run), patch.object(p.time,"monotonic",side_effect=iter([100,100,107,119,119,119,119,119,119])):
            raw=p.collect(MATRIX,PROFILE,"/tmp")
        self.assertEqual(calls,[(NAMES[0],20),(NAMES[1],13)])
        self.assertEqual(raw["runtime"]["packages"],{NAMES[0]:PACKAGES[NAMES[0]]})
        self.assertEqual(raw["dpkg_package_errors"][NAMES[1]],"command_timeout")
        self.assertTrue(all(raw["dpkg_package_errors"][n]=="deadline_exhausted" for n in NAMES[2:]))

    def test_deadline_exhausted_without_timeout(self):
        ticks=iter([100,100,121,121,121,121,121,121,121])
        with patch.object(p.time,"monotonic",side_effect=ticks), patch.object(p.subprocess,"run",side_effect=simulated()) as run:
            raw=p.collect(MATRIX,PROFILE,"/tmp")
        self.assertEqual(len([c for c in run.call_args_list if c.args[0][0]=="dpkg-query"]),1)
        self.assertEqual(raw["runtime"]["packages"],{NAMES[0]:PACKAGES[NAMES[0]]})
        self.assertEqual(raw["dpkg_missing_packages"],sorted(NAMES[1:]))

    @unittest.skipUnless(shutil.which("dpkg-query"),"dpkg-query unavailable")
    def test_real_dpkg_status_database(self):
        # No package installation, root, or host state mutation.
        real_run=subprocess.run
        with tempfile.TemporaryDirectory() as d:
            rows=[]
            for n in NAMES:
                state="deinstall ok config-files" if n==NAMES[0] else "install ok installed"
                rows.append(f"Package: {n}\nStatus: {state}\nArchitecture: amd64\nVersion: {PACKAGES[n]}\nMaintainer: Test <test@example.invalid>\nDescription: fixture\n")
            Path(d,"status").write_text("\n".join(rows))
            def run(argv,**kwargs):
                if argv[0]=="dpkg-query":
                    return real_run([argv[0],f"--admindir={d}",*argv[1:]],**kwargs)
                return simulated()(argv,**kwargs)
            with patch.object(p.subprocess,"run",side_effect=run):
                raw=p.collect(MATRIX,PROFILE,"/tmp")
        self.assertEqual(raw["dpkg_missing_packages"],[NAMES[0]])
        self.assertEqual(raw["dpkg_package_errors"],{NAMES[0]:"not_installed"})
        self.assertEqual(raw["runtime"]["packages"],{n:PACKAGES[n] for n in NAMES[1:]})
