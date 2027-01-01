from experiments.ps5_eval_tables import README_MEANS, build_report


def test_synthetic_eval_tables_report_means_and_hdr_overhead():
    images = ("Lena.bmp", "Barbara.bmp", "Peppers.bmp", "yacht.bmp")
    results_std = []
    rev_std = []
    for payload, means in README_MEANS.items():
        for image in images:
            results_std.append({
                "image": image,
                "bits": payload,
                "method": "CNNP",
                "psnr": means["CNNP"],
                "ssim": 0.99,
                "sec": 1.0,
            })
            rev_std.extend(
                (
                    {
                        "image": image,
                        "bits": payload,
                        "method": "CNNP",
                        "psnr": means["CNNP"],
                        "image_exact": True,
                        "message_exact": True,
                    },
                    {
                        "image": image,
                        "bits": payload,
                        "method": "CNNP+spread4 (reversible)",
                        "psnr": means["CNNP"] + 0.5,
                        "image_exact": True,
                        "message_exact": True,
                    },
                )
            )

    hdr_entries = [
        {
            "source": "synthetic.csv",
            "image": "sample.exr",
            "channel": "R",
            "method": "enc",
            "predictor": "cnn",
            "two_pass": "False",
            "payload_size": "1000",
            "header_size": "120",
            "location_map_size": "80",
            "side_information_bits": "8",
        }
    ]

    report = build_report(results_std, [], rev_std, hdr_entries)

    assert "results_std CNNP mean 55.4700 dB; README 55.47 dB" in report
    assert (
        "ENC row label: ENC (complexity-sorted), repository implementation, "
        "not the original ICNNP code."
    ) in report
    assert "40 | 8 | 120 | 12.00% of 1,000 bits" in report
    assert "already inside header_size" in report
