import os
import unittest
from unittest.mock import patch
import lium_job as job
import test_job


class QwenSelection(unittest.TestCase):
    def setUp(self):
        names=('WORKLOAD','POD_PREFIX','PACKAGE_FILES','RUN_MODE','HERE','RESULTS','REMOTE','CONFIRM','QUOTE_CONFIRM','MAX_RENT_ATTEMPTS','MAX_PRICE','MIN_RAM','MIN_DISK','MIN_DOWN','TARGET_MINUTES','TARGET_TIER')
        restore=patch.multiple(job,**{n:getattr(job,n) for n in names});restore.start();self.addCleanup(restore.stop)
        with patch.dict(os.environ,{'QWEN_TIER':'secure','QWEN_MINUTES':'30'},clear=True):job.configure_qwen()
        self.node=test_job.SafetyTests().node()|{'tier':'secure','price_per_gpu_hour':.20,'ram_gb':55,'disk_free_gb':100,'network_download_mbps':300}

    def test_price_tier_resources_and_quote(self):
        self.assertEqual(job.MAX_RENT_ATTEMPTS,1);self.assertEqual(job.TARGET_MINUTES,30)
        self.assertEqual(job.pod_name('123'),'qwen4-bench-123')
        self.assertTrue(all((job.HERE/p).is_file() for p in job.PACKAGE_FILES))
        def offers(node): return job.candidate_offers({'count':1,'nodes':[node]})
        offer=offers(self.node)[0]
        for field,value in [('tier','spot'),('price_per_gpu_hour',.201),('ram_gb',54),('disk_free_gb',99),('network_download_mbps',None),('network_download_mbps',299)]:
            self.assertEqual(offers(self.node|{field:value}),[])
        payload=job.dryrun_payload('pub','123');self.assertTrue(payload['dry_run']);self.assertEqual(payload['min_ram_gb'],55);self.assertEqual(payload['min_disk_gb'],100);self.assertEqual(payload['min_download_mbps'],300);self.assertEqual(payload['max_price_per_gpu_hour'],.20)
        paid=job.provision_payload('pub','123',offer);self.assertEqual(paid['expected_price_per_gpu_hour'],.19);self.assertEqual(paid['termination_hours'],1);self.assertFalse(paid['move_on_failed_start'])
        self.assertFalse(job.valid_price(.201))

    def test_context_isolated_and_wrong_name_guard(self):
        env={'CONFIRM':job.CONFIRM,'GITHUB_REPOSITORY':'ILayZ/lumine2-fnaf','GITHUB_REF':'refs/heads/main','GITHUB_RUN_ATTEMPT':'1','GITHUB_RUN_ID':'123','GITHUB_WORKFLOW_REF':'ILayZ/lumine2-fnaf/.github/workflows/qwen4-gpu.yml@refs/heads/main','GITHUB_EVENT_NAME':'workflow_dispatch','GITHUB_ACTOR':'ILayZ','GITHUB_TRIGGERING_ACTOR':'ILayZ','LIUM_API_KEY':'fake'}
        with patch.dict(os.environ,env,clear=True):self.assertEqual(job.checked_context()[0],'123')
        with patch.object(job,'api') as api:
            with patch.dict(os.environ,env|{'GITHUB_WORKFLOW_REF':'wrong'},clear=True),self.assertRaises(SystemExit):job.main()
            self.assertEqual(job.delete_and_verify('fake','123e4567-e89b-12d3-a456-426614174000','aloma-bench-123'),'identity_mismatch_check_dashboard')
            api.assert_not_called()

if __name__=='__main__':unittest.main()
