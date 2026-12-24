"""Negative controls for the YouTube tags and playlist, merged into negative_controls.CONTROLS.

Each control is (what the guard does, the file it lives in, the exact guard text, what replaces it, the tests that must
then fail). negative_controls.py copies the checkout, makes the replacement once, and runs those tests there.
"""

CONTROLS = [
    (': the tags go on the YouTube request only',
     'zernio.py',
     '    if target == "youtube":\n        data: dict = {"visibility": "public", "madeForKids": False}',
     '    if tags:\n        body["tags"] = list(tags)\n    if target == "youtube":\n        data: dict = {"visibility": "public", "madeForKids": False}',
     ['test_zernio.ZernioClientContract.test_2800_the_youtube_request_alone_carries_the_tags_and_the_playlist']),
    (": the playlist is YouTube's platformSpecificData.playlistId",
     'zernio.py',
     '        if playlist_id:\n            data["playlistId"] = playlist_id\n',
     '',
     ['test_zernio.ZernioClientContract.test_2800_the_youtube_request_alone_carries_the_tags_and_the_playlist',
      'test_publish.YouTubeTagsAndPlaylist.test_the_youtube_request_carries_the_configured_tags_and_playlist_and_no_other_target_does']),
    (": the YouTube entry's tags and playlist reach its request",
     'publish.py',
     'tags=st.get("tags"), playlist_id=st.get("playlistId"))',
     ')',
     ['test_publish.YouTubeTagsAndPlaylist.test_the_youtube_request_carries_the_configured_tags_and_playlist_and_no_other_target_does']),
    (': a retry sends what the first try sent (settings fixed when the Short starts)',
     'publish.py',
     'tags=st.get("tags"), playlist_id=st.get("playlistId"))',
     'tags=youtube_settings(CONFIG).get("tags") if target == "youtube" else None,\n                             playlist_id=youtube_settings(CONFIG).get("playlistId") if target == "youtube" else None)',
     ['test_publish.YouTubeTagsAndPlaylist.test_a_short_keeps_the_tags_and_playlist_it_started_with',
      'test_publish.YouTubeTagsAndPlaylist.test_a_short_started_without_them_is_resent_without_them']),
    (": YouTube's 500-character limit on the tag list",
     'publish.py',
     '    if total > zernio.YOUTUBE_TAGS_MAX:\n',
     '    if False:\n',
     ['test_publish.YouTubeSettingsTest.test_each_rule_says_what_is_wrong',
      'test_publish.YouTubeTagsAndPlaylist.test_a_wrong_setting_stops_the_run_before_anything_is_read_or_sent']),
    ("a config.json that can't be read stops the run",
     'publish.py',
     '    except (OSError, ValueError) as error:\n        raise PublishFailure(',
     '    except (OSError, ValueError) as error:\n        return {}\n        raise PublishFailure(',
     ['test_publish.YouTubeTagsAndPlaylist.test_a_config_that_cannot_be_read_stops_the_run',
      'test_publish.YouTubeSettingsTest.test_a_settings_file_that_cannot_be_read_stops_the_run']),
]
