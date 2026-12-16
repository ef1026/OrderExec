from pathlib import Path
import tempfile
import unittest

from run_plan6_reference_cache import CachedGroups,new_json,sha


class CacheTests(unittest.TestCase):
    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        root=Path(self.tmp.name).resolve();self.paths=[]
        for name in ('a','b','c'):
            path=root/name;path.mkdir();new_json(path/'complete.json',{'identity':{'name':name}});self.paths.append(path)
        self.allowed={str(p):sha(p/'complete.json') for p in self.paths};self.constructed=[]
        self.status={'VmRSS':1,'MemAvailable':90,'MemTotal':100}
        def constructor(path,device,identity):
            group={'path':path,'device':device,'number':len(self.constructed)};self.constructed.append(group);return group
        self.cache=CachedGroups(constructor,self.allowed,lambda:dict(self.status),max_groups=2,rss_limit=20)

    def test_same_group_reused_without_reconstructing(self):
        first=self.cache(self.paths[0]);self.assertIs(first,self.cache(self.paths[0]))
        self.assertEqual((self.cache.loads,self.cache.hits),(1,1))

    def test_eviction_follows_use_order_and_reloads(self):
        a,b,c=self.paths;self.cache(a);self.cache(b);self.cache(a);self.cache(c)
        self.assertNotIn((str(b),'cpu'),self.cache.groups)
        self.cache(b);self.assertEqual(self.cache.loads,4);self.assertEqual(len(self.cache.groups),2)

    def test_device_is_part_of_cache_identity(self):
        a=self.cache(self.paths[0]);b=self.cache(self.paths[0],'cpu:0')
        self.assertIsNot(a,b);self.assertEqual(self.cache.loads,2)

    def test_changed_manifest_is_rejected_even_on_hit(self):
        self.cache(self.paths[0]);(self.paths[0]/'complete.json').write_text('{}')
        with self.assertRaisesRegex(ValueError,'unregistered or changed'):self.cache(self.paths[0])

    def test_unknown_path_and_wrong_identity_rejected(self):
        with self.assertRaises(ValueError):self.cache(self.paths[0].parent)
        with self.assertRaisesRegex(ValueError,'identity changed'):self.cache(self.paths[0],identity={'name':'wrong'})

    def test_host_headroom_is_checked_on_cache_hits(self):
        self.cache(self.paths[0]);self.status['MemAvailable']=19
        with self.assertRaisesRegex(MemoryError,'headroom'):self.cache(self.paths[0])

    def test_single_group_over_rss_limit_is_rejected(self):
        self.status['VmRSS']=21
        with self.assertRaisesRegex(MemoryError,'retained-memory'):self.cache(self.paths[0])

    def test_clear_releases_all_cached_references(self):
        self.cache(self.paths[0]);self.cache.clear();self.assertEqual(len(self.cache.groups),0)


if __name__=='__main__':unittest.main()
