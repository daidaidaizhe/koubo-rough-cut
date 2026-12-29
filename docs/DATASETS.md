# Test datasets and redistribution

The scripts in `tests/` can construct labelled rough-cut tests from KeSpeech clips. They do not contain the dataset itself.

Before using those scripts, obtain KeSpeech from the official project and review its license:

- Project: <https://github.com/tzyll/KeSpeech>
- License: <https://github.com/tzyll/KeSpeech/blob/main/dataset_license.md>

At the time of this repository's initial publication, the license states:

- use is limited to non-commercial purposes;
- only technical modifications necessary to use the dataset are allowed;
- adaptations are prohibited;
- the dataset may not be distributed to third parties.

The license defines synchronizing the dataset with a moving image as an adaptation. For that reason, the original development samples (`real_talk.mp4`, `real2_talk.mp4`, `real3_talk.mp4`, `long_test.mp4`) and their generated truth files are excluded from this repository.

The reproduction scripts remain for auditability and local experimentation. Running them does not grant any additional rights to use or redistribute KeSpeech.

If you need a public demo that can be redistributed, record your own audio with informed consent or use source material whose license explicitly permits adaptation and redistribution.
