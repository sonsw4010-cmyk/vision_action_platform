from django.contrib.auth import get_user_model
from django.test import TestCase
from django.urls import reverse
from rest_framework import serializers as drf_serializers

from .models import AnalysisJob
from .serializers import AnalysisJobSerializer, validate_allowed_camera_url


class CameraUrlSecurityTests(TestCase):
    def setUp(self):
        User = get_user_model()
        self.user = User.objects.create_user(username="tester", password="test-password-123")

    def test_private_lan_ip_allowed(self):
        self.assertTrue(validate_allowed_camera_url("http://192.168.0.10:8080/video"))
        self.assertTrue(validate_allowed_camera_url("http://10.0.0.5:8080/video"))
        self.assertTrue(validate_allowed_camera_url("rtsp://172.16.1.20:554/stream"))

    def test_ssrf_targets_blocked(self):
        blocked_urls = [
            "http://evil.com/video",
            "http://8.8.8.8/video",
            "http://localhost:8001/health",
            "http://127.0.0.1:6379/",
            "http://169.254.169.254/latest/meta-data/",
            "file:///etc/passwd",
        ]
        for bad_url in blocked_urls:
            with self.subTest(url=bad_url):
                with self.assertRaises(drf_serializers.ValidationError):
                    validate_allowed_camera_url(bad_url)

    def test_serializer_blocks_ssrf_on_patch_update(self):
        job = AnalysisJob.objects.create(
            user=self.user,
            title="LAN camera job",
            input_type="camera",
            camera_url="http://192.168.0.10:8080/video",
        )
        serializer = AnalysisJobSerializer(
            instance=job,
            data={"camera_url": "http://169.254.169.254/latest/meta-data/"},
            partial=True,
        )
        self.assertFalse(serializer.is_valid())

    def test_camera_stream_proxy_rejects_disallowed_url(self):
        self.client.force_login(self.user)
        url = reverse("camera_stream_proxy")
        resp = self.client.get(url, {"url": "http://127.0.0.1:8001/health"})
        self.assertEqual(resp.status_code, 400)
        resp_meta = self.client.get(url, {"url": "http://169.254.169.254/latest/meta-data/"})
        self.assertEqual(resp_meta.status_code, 400)
