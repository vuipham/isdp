"""Text of the report (Vietnamese). Numbers in chapter 4 come from results/summary.json and records."""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIG = os.path.join(ROOT, "figures")


def vn(x, d=3):
    """Vietnamese decimal comma."""
    return f"{x:.{d}f}".replace(".", ",")


def load(tag, name="records.jsonl"):
    p = os.path.join(ROOT, "results", tag, name)
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


# ============================================================================= abstract
def abstract(r, R):
    r.h1("TÓM LƯỢC")
    r.h2("Tiếng Việt", toc=False)
    r.para(R["abstract_vi"])
    r.para("*Từ khóa: " + "; ".join(sorted(R["kw_vi"], key=str.lower)) + "*", align="left")
    r.h2("Abstract", toc=False)
    r.para(R["abstract_en"])
    r.para("*Keywords: " + "; ".join(sorted(R["kw_en"], key=str.lower)) + "*", align="left")


# ============================================================================= introduction
def introduction(r):
    r.h1("PHẦN GIỚI THIỆU")
    r.h2("1. Đặt vấn đề")
    r.para("Mô hình sinh chú thích ảnh (image captioning) nhận một bức ảnh và trả về một câu mô tả bằng ngôn ngữ tự "
           "nhiên. Các hệ thống phổ biến hiện nay đều theo khuôn mẫu mã hoá – giải mã: một bộ mã hoá ảnh (thường là "
           "Vision Transformer – ViT) biến ảnh thành chuỗi vector đặc trưng, sau đó một bộ giải mã ngôn ngữ (thường là "
           "transformer kiểu GPT) sinh câu mô tả dựa trên các vector đó. Chú thích tự động được dùng trong công cụ đọc "
           "màn hình cho người khiếm thị, gắn thẻ và tìm kiếm ảnh, và ngày càng nhiều trong các quy trình kiểm duyệt "
           "nội dung, nơi văn bản mô tả ảnh được đưa tiếp vào bộ lọc từ khoá hoặc mô hình ngôn ngữ.")
    r.para("Chính vị trí \"cửa ngõ\" đó khiến tính bền vững (robustness) của mô hình sinh chú thích trở thành vấn đề an "
           "ninh. Nếu kẻ tấn công thêm vào ảnh một lượng nhiễu nhỏ, mắt người gần như không nhận ra nhưng làm mô hình "
           "mô tả sai lệch hoặc mô tả đúng theo nội dung kẻ tấn công chọn trước, thì mọi hệ thống phía sau tin vào chú "
           "thích đều có thể bị đánh lừa: một ảnh vi phạm có thể được mô tả như ảnh vô hại, hoặc người khiếm thị nhận "
           "được thông tin sai về những gì đang hiển thị.")
    r.para("Lapid và Sipper (2023) đề xuất một tấn công như vậy dưới mô hình đe doạ \"hộp xám\" (gray-box): kẻ tấn công "
           "chỉ cần bộ mã hoá ảnh của hệ thống, không cần bộ giải mã và không cần gửi truy vấn tới hệ thống trong lúc "
           "tạo nhiễu. Tác giả báo cáo tấn công thành công trên mô hình ViT-GPT2 – mô hình sinh chú thích được tải "
           "nhiều nhất trên Hugging Face – và trên cả dịch vụ suy luận do Hugging Face vận hành. Nếu kết quả này đứng "
           "vững, việc công khai hoặc dùng lại các bộ mã hoá ảnh tiền huấn luyện là một bề mặt tấn công thực tế. Đề "
           "tài này đặt câu hỏi: các kết quả đó có tái lập được từ mã nguồn công khai hay không, và chúng còn đúng "
           "đến đâu khi kiểm tra chặt hơn về độ đo, ngân sách tính toán và giả định về hiểu biết của kẻ tấn công.")

    r.h2("2. Tổng quan các nghiên cứu liên quan")
    r.para("**Tấn công đối kháng.** Szegedy và cộng sự (2014) và Goodfellow và cộng sự (2015) cho thấy mạng nơ-ron có "
           "thể bị đánh lừa bởi nhiễu rất nhỏ được tối ưu có chủ đích. Madry và cộng sự (2018) chuẩn hoá cách tạo nhiễu "
           "bằng hạ gradient có chiếu (Projected Gradient Descent – PGD) trong quả cầu chuẩn ℓ∞, còn Carlini và Wagner "
           "(2017) dùng hàm mục tiêu có thêm số hạng phạt chuẩn ℓ₂. Theo mức hiểu biết về mô hình nạn nhân, tấn công "
           "được chia thành hộp trắng (biết toàn bộ mô hình), hộp đen (chỉ truy vấn đầu vào – đầu ra) và hộp xám (biết "
           "một phần, ví dụ một khối của mô hình).")
    r.para("**Tấn công lên mô hình sinh chú thích và mô hình thị giác – ngôn ngữ.** Show-and-Fool (Chen và cộng sự, "
           "2018) là một trong những công trình đầu tiên tạo nhiễu cho mô hình CNN–LSTM, theo mô hình hộp trắng (cần "
           "cả bộ giải mã). Aafaq và cộng sự (2023) đề xuất tấn công hộp xám không phụ thuộc mô hình ngôn ngữ bằng "
           "mạng sinh đối kháng, đòi hỏi huấn luyện thêm một bộ sinh nhiễu. Zhao và cộng sự (2023) đánh giá độ bền của "
           "các mô hình thị giác – ngôn ngữ lớn bằng cách khớp đặc trưng của bộ mã hoá ảnh với một ảnh đích, một ý "
           "tưởng gần với phiên bản có định hướng của bài gốc. Điểm riêng của Lapid và Sipper (2023) là đơn giản: "
           "chỉ tối ưu độ tương đồng cosine giữa vector đặc trưng của ảnh gốc và ảnh đối kháng trên bộ mã hoá ViT.")
    r.para("**Tái lập trong học máy.** Pineau và cộng sự (2021) chỉ ra rằng phần lớn kết quả học máy khó tái lập vì thiếu "
           "mã, thiếu siêu tham số hoặc thiếu mô tả quy trình đánh giá. Trong bảo mật học máy, Athalye và cộng sự "
           "(2018) cho thấy một lỗi nhỏ trong cách đánh giá có thể khiến một phòng thủ hoặc tấn công trông mạnh hơn "
           "thực tế. Vì vậy, nghiên cứu tái lập không chỉ chạy lại mã mà còn kiểm tra xem độ đo có đo đúng điều tuyên "
           "bố hay không.")

    r.h2("3. Mục tiêu đề tài")
    r.bullets([
        "Đọc hiểu và phân tích phản biện phương pháp, mô hình đe doạ và các tuyên bố (claim) của Lapid và Sipper (2023).",
        "Dựng lại môi trường, chạy lại thực nghiệm từ mã nguồn công khai trên phần cứng không có GPU; ghi nhận và xử lý "
        "các vấn đề tái lập.",
        "So sánh định lượng kết quả tái lập với Bảng 1 của bài gốc (trung bình ± độ lệch chuẩn, 3 seed) và giải thích "
        "sai khác bằng thực nghiệm đối chứng.",
        "Mở rộng thực nghiệm theo hướng an ninh: thay đổi đặc trưng bị tấn công, giảm hiểu biết của kẻ tấn công và kiểm "
        "tra độ bền của nhiễu trước các biến đổi ảnh thường gặp khi triển khai.",
    ])
    r.h2("4. Đóng góp của đề tài")
    r.bullets([
        "**Gói tái lập chạy bằng một lệnh** (môi trường cố định, dữ liệu kiểm tra SHA-256, nhật ký từng ảnh), kèm bản port "
        "được kiểm chứng với mã gốc đã vá tối thiểu (trùng khớp từng bit ở kịch bản không định hướng).",
        "**Đánh giá lại độ đo của bài gốc:** chỉ ra hai vấn đề của cách tính CLIP score và bổ sung độ đo dựa trên chú "
        "thích (tỷ lệ thành công), chất lượng ảnh (PSNR, SSIM) và đánh giá trên ảnh 8-bit thực tế.",
        "**Phát hiện về cài đặt:** mã gốc tấn công vào `pooler_output` – đầu ra mà bộ giải mã GPT-2 không sử dụng; ràng "
        "buộc ε gần như không hoạt động ở ε ≥ 0,2 với ngân sách bước đã dùng; kết quả từng ảnh nhạy với số luồng CPU.",
        "**Ba mở rộng có đối chứng** (E1–E3) và khuyến nghị cụ thể cho tác giả gốc.",
    ])
    r.h2("5. Đối tượng và phạm vi nghiên cứu")
    r.para("Đối tượng là tấn công hộp xám của Lapid và Sipper (2023) trên mô hình ViT-GPT2 (checkpoint "
           "`ydshieh/vit-gpt2-coco-en` dùng trong mã và `nlpconnect/vit-gpt2-image-captioning` được trích trong bài) với "
           "bộ dữ liệu Flickr30k. Phạm vi: tái lập Bảng 1 (không định hướng và có định hướng, 4 mức ε) và tuyên bố "
           "chuyển giao. Theo gợi ý của đề tài, nhóm giữ nguyên 1.000 bước tối ưu như bài gốc nhưng chạy trên tập con 24 "
           "ảnh (3 seed × 8 ảnh) thay cho 1.000 ảnh, trên GPU NVIDIA T4 của Kaggle; một thí nghiệm đối chứng 100 bước "
           "được dùng để kiểm tra độ nhạy theo ngân sách bước. Toàn bộ tấn công chạy trên mô hình và máy của nhóm; "
           "thí nghiệm trên dịch vụ Hugging Face của bài gốc được thay bằng chạy cục bộ cùng checkpoint, vì quy định "
           "môn học không cho phép thử nghiệm trên hệ thống của bên thứ ba.")
    r.h2("6. Phương pháp nghiên cứu")
    r.bullets([
        "**Nghiên cứu tài liệu và mã nguồn:** đối chiếu từng dòng giữa bài báo và mã (commit e6d6967) để tách rõ chi tiết "
        "nào lấy từ bài, chi tiết nào chỉ có trong mã.",
        "**Thực nghiệm tái lập:** chạy lại thuật toán với cùng siêu tham số, cố định seed, ghi lại mọi lỗi và cách khắc phục.",
        "**Thực nghiệm đối chứng và mở rộng:** mỗi giả thuyết được kiểm tra trên cùng tập ảnh với cấu hình gốc (so sánh "
        "cặp), dùng cùng độ đo.",
    ])
    r.h2("7. Bố cục của báo cáo")
    r.bullets([
        "Chương 1 – Bài toán và mô hình đe doạ: mô hình ViT-GPT2, phương pháp tấn công gốc và các claim được chọn.",
        "Chương 2 – Thiết kế thực nghiệm tái lập: dữ liệu, môi trường, siêu tham số, độ đo và thiết kế mở rộng.",
        "Chương 3 – Cài đặt và dựng lại thực nghiệm: các vấn đề tái lập, kiểm chứng tương đương mã, ngân sách tính toán.",
        "Chương 4 – Kết quả và thảo luận: so sánh với bài gốc, kết quả mở rộng, ý nghĩa an toàn bảo mật.",
    ])


# ============================================================================= chapter 1
def chapter1(r):
    r.h1("Chương 1 – BÀI TOÁN VÀ MÔ HÌNH ĐE DOẠ", center=True)
    r.h2("1.1. Mô hình nạn nhân ViT-GPT2")
    r.para("ViT-GPT2 ghép một bộ mã hoá ViT-Base/16 (tiền huấn luyện trên ImageNet-21k, Ridnik và cộng sự, 2021; "
           "Dosovitskiy và cộng sự, 2021) với bộ giải mã GPT-2 (Radford và cộng sự, 2019), sau đó tinh chỉnh trên dữ "
           "liệu chú thích COCO. Ảnh được đổi kích thước về 224 × 224 và chuẩn hoá về [−1, 1] (trung bình và độ lệch "
           "chuẩn đều bằng 0,5), rồi chia thành 196 mảnh 16 × 16. Bộ mã hoá trả về chuỗi 197 vector 768 chiều "
           "(`last_hidden_state`, gồm 196 mảnh và một token CLS); GPT-2 đọc chuỗi này qua cơ chế cross-attention và "
           "sinh chú thích bằng beam search (4 beam, tối đa 16 token). Lớp ViT trong thư viện transformers còn có "
           "một đầu ra phụ `pooler_output` (token CLS đi qua một lớp tuyến tính và hàm tanh) nhưng lớp ghép "
           "VisionEncoderDecoder chỉ chuyển `last_hidden_state` sang bộ giải mã. Nhóm kiểm chứng điều này bằng trọng số: so "
           "với ViT-in21k công khai, 198/200 tensor của bộ mã hoá đã thay đổi trong quá trình tinh chỉnh, chỉ riêng hai "
           "tensor của lớp pooler giữ nguyên – dấu hiệu rằng lớp này không nhận gradient, tức không tham gia sinh chú thích.")
    r.h2("1.2. Phương pháp tấn công của bài gốc")
    r.para("Gọi f_θ là bộ mã hoá ảnh, x là ảnh gốc và δ là nhiễu cộng vào ảnh. Bài gốc tìm δ bằng cách giải bài toán "
           "tối ưu có ràng buộc sau, trong đó CS là độ tương đồng cosine giữa hai vector:")
    r.equation("L_{u} = CS(f_θ(x), f_θ(x + δ))   (không định hướng)", 1)
    r.equation("L_{t} = 1 − CS(f_θ(x_{đích}), f_θ(x + δ))   (có định hướng)", 2)
    r.equation("min_{δ}  L + λ‖δ‖_{2}   với   ‖δ‖_{∞} ≤ ε", 3)
    r.para("Ở trường hợp không định hướng, tối ưu (1) đẩy biểu diễn của ảnh đối kháng ra xa ảnh gốc để bộ giải mã sinh "
           "một câu khác hẳn. Ở trường hợp có định hướng, (2) kéo biểu diễn về gần biểu diễn của một ảnh đích do kẻ tấn "
           "công chọn, với kỳ vọng bộ giải mã sinh đúng chú thích của ảnh đích. Số hạng λ‖δ‖₂ (λ = 0,1) giữ nhiễu nhỏ "
           "về tổng thể, còn ràng buộc ℓ∞ giới hạn thay đổi của từng điểm ảnh. Bài toán được giải bằng Adam (tốc độ học "
           "0,01) với bộ điều độ ReduceLROnPlateau (giảm 10 lần khi hàm mất mát không giảm trong 30 bước); sau mỗi bước "
           "nhiễu được cắt về [−ε, ε]. Hình 1 tóm tắt quy trình và vị trí của kẻ tấn công.")
    r.figure(os.path.join(FIG, "attack_overview.png"),
             "Tổng quan tấn công hộp xám và mô hình đe doạ (nhóm vẽ lại theo mô tả của bài gốc và mã nguồn)", 15.5)
    r.h2("1.3. Mô hình đe doạ")
    r.bullets([
        "**Hiểu biết:** kẻ tấn công có trọng số và gradient của bộ mã hoá ảnh f_θ đúng như trong hệ thống nạn nhân; "
        "không biết bộ giải mã, không biết cấu hình sinh câu.",
        "**Khả năng:** chỉnh sửa ảnh trước khi ảnh được đưa vào hệ thống, trong giới hạn ‖δ‖∞ ≤ ε; không truy vấn hệ "
        "thống trong lúc tối ưu (query-free).",
        "**Mục tiêu:** (i) không định hướng – chú thích sai lệch về ngữ nghĩa so với nội dung thật; (ii) có định hướng – "
        "hệ thống sinh chú thích của ảnh đích do kẻ tấn công chọn.",
        "**Giả định ngầm cần kiểm tra:** kẻ tấn công có đúng bản bộ mã hoá đã tinh chỉnh; ảnh đối kháng đến hệ thống "
        "dưới dạng tensor số thực, không bị lượng tử hoá, nén hay thay đổi kích thước.",
    ])
    r.para("Giả định cuối cùng ít khi đúng trong thực tế: ảnh được truyền dưới dạng tệp 8-bit (PNG/JPEG) và các nền tảng "
           "thường nén lại ảnh tải lên. Đây là cơ sở cho mở rộng E2 và E3 ở Chương 2.")
    r.h2("1.4. Các claim được chọn để kiểm chứng")
    r.para("Bài gốc chỉ có một bảng định lượng (Bảng 1) và các hình minh hoạ. Nhóm chọn bốn claim bao phủ toàn bộ kết "
           "quả định lượng và luận điểm an ninh chính của bài (Bảng 1).")
    r.table([
        ["Claim", "Nội dung", "Vị trí trong bài gốc", "Lý do chọn"],
        ["C1", "Tấn công không định hướng làm giảm CLIP score ở cả 4 mức ε (từ 0,27–0,36 xuống 0,155–0,189)",
         "Bảng 1 (Untargeted); Hình 3", "Kết quả định lượng chính"],
        ["C2", "Tăng ε không làm CLIP score giảm thêm (quan hệ không đơn điệu)", "Mục 4.2, đoạn 2",
         "Bài đưa giả thuyết nhưng không kiểm chứng"],
        ["C3", "Tấn công có định hướng làm giảm CLIP score (thấp nhất 0,134) và \"thường sinh đúng chú thích đích\"",
         "Bảng 1 (Targeted); Hình 4", "Kịch bản nguy hiểm nhất về an ninh"],
        ["C4", "Tấn công chỉ dùng bộ mã hoá, không phụ thuộc bộ giải mã và chuyển được sang mô hình được triển khai",
         "Đóng góp 1 và 3; Hình 5", "Luận điểm \"hộp xám\" của bài"],
    ], [1.6, 6.3, 3.6, 4.0], "Các claim được chọn để tái lập", size=11, align=["center", "left", "left", "left"])


# ============================================================================= chapter 2
def chapter2(r, subs):
    r.h1("Chương 2 – THIẾT KẾ THỰC NGHIỆM TÁI LẬP", center=True)
    r.h2("2.1. Dữ liệu")
    r.para("README của tác giả dẫn tới bản Flickr30k trên Kaggle (cần tài khoản), còn mã lại đọc một tệp "
           "`results_new.csv` và thư mục ảnh trên máy chủ riêng của tác giả; tệp này không được công bố và danh sách "
           "1.000 ảnh dùng trong bài cũng không có. Nhóm dùng bản sao công khai `lmms-lab/flickr30k` trên Hugging Face "
           "(định dạng parquet, mỗi ảnh có 5 chú thích gốc), lấy phân mảnh đầu tiên gồm 3.532 ảnh và kiểm tra bằng mã "
           "băm SHA-256 để bảo đảm người khác tải về đúng tệp.")
    st = [s["stats"] for s in subs]
    seen = sum(s["seen"] for s in st)
    skl = sum(s["skip_len"] for s in st)
    skt = sum(s["skip_tau"] for s in st)
    kept = sum(len(s["sources"]) + len(s["targets"]) for s in subs)
    r.para("Bộ lọc giữ nguyên như bài gốc: với mỗi ảnh, chọn ngẫu nhiên một chú thích gốc y, cho mô hình sinh chú thích "
           "ŷ và chỉ giữ ảnh nếu độ tương đồng cosine giữa vector văn bản CLIP ViT-B/32 (Radford và cộng sự, 2021) của "
           f"ŷ và y đạt ít nhất τ = 0,7, đồng thời y không dài quá 76 ký tự (điều kiện có trong mã). Trên {seen} ảnh đã "
           f"duyệt, {skl} ảnh bị loại vì chú thích dài và {skt} ảnh bị loại vì không đạt τ; tỷ lệ qua bộ lọc là "
           f"{vn(100 * kept / (seen - skl), 1)}%. Với mỗi seed (0, 1, 2), 8 ảnh đầu tiên qua bộ lọc là ảnh nguồn và 8 ảnh "
           "tiếp theo là ảnh đích cho tấn công có định hướng; ảnh giữa các seed không trùng nhau (Bảng 2).")
    r.table([["Hạng mục", "Bài gốc", "Tái lập"],
             ["Nguồn dữ liệu", "Kaggle + tệp CSV riêng (không công bố)", "HF `lmms-lab/flickr30k`, phân mảnh 0/9"],
             ["Số ảnh được tấn công / cấu hình", "1.000 (ngẫu nhiên, không cố định seed)", "24 (3 seed × 8 ảnh, cố định)"],
             ["Cặp nguồn – đích (có định hướng)", "Ảnh thứ 1 và thứ 6 của một batch ngẫu nhiên", "Ảnh thứ i và thứ 8+i của cùng seed"],
             ["Bộ lọc", "CLIP text cosine ≥ 0,7", "Giữ nguyên"],
             ["Tỷ lệ qua bộ lọc", "Không báo cáo", f"{vn(100 * kept / (seen - skl), 1)}% ({kept}/{seen - skl})"]],
            [5.0, 5.4, 5.6], "Dữ liệu dùng trong bài gốc và trong tái lập", size=11)

    r.h2("2.2. Môi trường và phần cứng")
    r.para("Nhóm cố định phiên bản theo `requirements.txt` của tác giả cho các thư viện quyết định kết quả và ghi lại "
           "toàn bộ trong `env/requirements.lock.txt`, `env/setup.sh` và `env/Dockerfile` (Bảng 3). Thực nghiệm chính chạy "
           "trên Kaggle bằng notebook tự chứa `notebooks/isdp_kaggle.ipynb` (dựng cùng môi trường Python 3.10.9 bằng uv, "
           "chạy hai hàng đợi song song trên hai GPU, tổng 4,7 giờ GPU, khoảng 3 giờ thực); máy cá nhân chỉ có CPU được dùng cho kiểm chứng mã "
           "và một thí nghiệm đối chứng phần cứng.")
    r.table([["Thành phần", "Mã gốc (requirements.txt / README)", "Tái lập"],
             ["Python", "3.10.9", "3.10.9 (cài bằng uv)"],
             ["PyTorch / torchvision", "2.0.0 / 0.15.1 (CUDA)", "2.0.0+cu118 (GPU); 2.0.0+cpu (CPU)"],
             ["transformers", "4.26.1", "4.26.1"],
             ["CLIP (OpenAI)", "commit a9b1bf5", "commit a9b1bf5 (+ setuptools 69.5.1)"],
             ["numpy / Pillow", "1.24.2 / 9.4.0", "1.24.2 / 9.4.0"],
             ["Phần cứng (thực nghiệm chính)", "GPU (không nêu loại)", "Kaggle, 2 × NVIDIA Tesla T4 (16 GB), CUDA 11.8"],
             ["Phần cứng (kiểm chứng mã, đối chứng CPU)", "—", "Intel Core i7-1185G7, 4 nhân/8 luồng, 32 GB RAM; 4 luồng"]],
            [4.2, 5.6, 6.2], "Môi trường của mã gốc và của nhóm", size=11)

    r.h2("2.3. Siêu tham số")
    r.para("Bảng 4 liệt kê mọi siêu tham số và nguồn của chúng. Chi tiết chỉ có trong mã được đánh dấu \"Mã\"; những "
           "điểm nhóm tự quyết định do giới hạn tài nguyên được đánh dấu \"Nhóm\".")
    r.table([["Siêu tham số", "Giá trị", "Nguồn"],
             ["Bộ tối ưu, tốc độ học", "Adam (β₁ = 0,9; β₂ = 0,999), lr = 0,01", "Bài + Mã"],
             ["Bộ điều độ", "ReduceLROnPlateau: patience 30, factor 0,1, cooldown 30", "Bài (patience, factor) + Mã (cooldown)"],
             ["λ (trọng số ℓ₂)", "0,1", "Bài + Mã"],
             ["ε", "0,05; 0,1; 0,2; 0,3 – trong không gian đã chuẩn hoá [−1, 1]", "Bài (giá trị) + Mã (không gian)"],
             ["Đặc trưng bị tấn công", "`pooler_output` của ViT", "Chỉ có trong Mã"],
             ["Kẹp ảnh về [−1, 1]", "Có (không định hướng), không (có định hướng)", "Chỉ có trong Mã"],
             ["Sinh chú thích", "beam = 4, độ dài tối đa 16 token", "Chỉ có trong Mã"],
             ["Số bước tối ưu", "1.000 (đối chứng: 100)", "Bài + Mã"],
             ["Số ảnh, seed", "24 ảnh/cấu hình; seed 0, 1, 2", "Nhóm (bài: 1.000 ảnh, không seed)"]],
            [4.3, 7.5, 4.2], "Siêu tham số và nguồn gốc", size=11, align=["left", "left", "left"])

    r.h2("2.4. Độ đo")
    r.para("Bài gốc chỉ dùng CLIP score – độ tương đồng cosine giữa vector ảnh và vector văn bản của CLIP ViT-B/32, "
           "chưa nhân hệ số 2,5 như CLIPScore của Hessel và cộng sự (2021). Đọc mã, nhóm thấy hai vấn đề: (i) cột "
           "\"No Attack\" là CLIP(ảnh gốc, chú thích do người viết) còn cột \"Our Attack\" là CLIP(ảnh đối kháng, chú "
           "thích do mô hình sinh ra cho chính ảnh đó) – hai đại lượng khác nhau, nên mức giảm có thể đến một phần từ "
           "việc thay chú thích người viết bằng chú thích máy; (ii) ảnh được đưa vào CLIP dưới dạng tensor đã chuẩn hoá "
           "theo ViT, bỏ qua bước tiền xử lý riêng của CLIP. Ngoài ra, CLIP(ảnh đối kháng, chú thích đối kháng) thấp "
           "chưa chắc nghĩa là tấn công thành công, vì ảnh đối kháng cũng đã bị biến đổi.")
    r.para("Nhóm vì vậy báo cáo song song hai nhóm độ đo. **(a) Độ đo của bài gốc**, tính đúng như mã, để so sánh trực "
           "tiếp với Bảng 1. **(b) Độ đo hiệu chỉnh**, tính trên ảnh đối kháng đã lưu thành PNG 8-bit (dạng mà kẻ tấn "
           "công thực sự phải gửi đi) với tiền xử lý chuẩn của CLIP:")
    r.bullets([
        "CLIP(x, ŷ_adv): chú thích đối kháng còn khớp với nội dung ảnh gốc đến đâu – thấp nghĩa là người dùng bị mô tả "
        "sai về ảnh thật.",
        "Tỷ lệ thành công không định hướng: TS(ŷ_gốc, ŷ_adv) < 0,7, với TS là độ tương đồng văn bản CLIP – dùng đúng "
        "ngưỡng τ mà bài gốc dùng để coi hai chú thích là \"cùng nghĩa\".",
        "Tỷ lệ thành công có định hướng: TS(ŷ_đích, ŷ_adv) ≥ 0,9, kèm tỷ lệ trùng khớp tuyệt đối với chú thích đích.",
        "Độ khó nhận biết: PSNR, SSIM (Wang và cộng sự, 2004) và ‖δ‖∞ thực tế theo thang 0–255.",
    ])

    r.h2("2.5. Thiết kế thực nghiệm mở rộng")
    r.table([["Mã", "Giả thuyết", "Thiết kế", "Đối chứng / độ đo"],
             ["E1", "Tấn công vào đặc trưng mà bộ giải mã thực sự đọc (`last_hidden_state`) hiệu quả hơn tấn công vào "
                    "`pooler_output`", "Đổi f_θ(·) trong (1)–(2) thành chuỗi 197 × 768 đã làm phẳng; ε = 0,05",
              "Cùng 24 ảnh của cấu hình gốc; tỷ lệ thành công, CLIP(x, ŷ_adv)"],
             ["E2", "Kẻ tấn công biết ít hơn giả định (chỉ có ViT-in21k công khai, không có bản đã tinh chỉnh) vẫn tấn "
                    "công được", "Tối ưu trên `google/vit-base-patch16-224-in21k`, đánh giá trên ViT-GPT2; ε = 0,05 và 0,1",
              "Cùng ảnh, cùng ε; tỷ lệ thành công"],
             ["E3", "Nhiễu bị phá bởi biến đổi ảnh thường gặp khi triển khai", "JPEG q = 75/50, làm mờ Gauss σ = 1, "
                    "thu nhỏ 0,5× rồi phóng lại; áp cho cả ảnh sạch và ảnh đối kháng",
              "Tỷ lệ thành công sau biến đổi; tỷ lệ chú thích ảnh sạch giữ nguyên (chi phí của phòng thủ)"]],
            [1.2, 5.0, 5.4, 4.4], "Thiết kế các thực nghiệm mở rộng", size=10.5, align=["center", "left", "left", "left"])
    r.para("Ngoài ra, hai thí nghiệm đối chứng được dùng để giải thích sai khác: (i) chạy lại toàn bộ cấu hình chính "
           "với 100 bước thay vì 1.000 (độ nhạy theo ngân sách tính toán); (ii) chạy cùng cấu hình 100 bước trên CPU và "
           "trên GPU (độ nhạy theo phần cứng). Mọi so sánh đều là so sánh cặp trên cùng ảnh, kiểm định bằng phép thử "
           "Wilcoxon có dấu hạng.")


# ============================================================================= chapter 3
def chapter3(r, conv, upc):
    r.h1("Chương 3 – CÀI ĐẶT VÀ DỰNG LẠI THỰC NGHIỆM", center=True)
    r.h2("3.1. Kho mã và quy trình chạy")
    r.para("Kho mã của nhóm gồm bản port của thuật toán (`isdp/core.py`), mỗi thực nghiệm một script trong `scripts/`, "
           "bản vá tối thiểu cho mã gốc (`patches/upstream_cpu.patch`) và tệp môi trường. Toàn bộ bảng và hình trong báo "
           "cáo được sinh lại bằng ba lệnh: `env/setup.sh`, `scripts/get_data.sh`, `run_all.sh` (và `run_extra.sh` cho "
           "các thí nghiệm đối chứng). Mỗi cặp (ảnh, ε) được ghi một dòng JSON gồm chú thích trước/sau, các CLIP score, "
           "PSNR, SSIM, hàm mất mát và thời gian chạy; script có thể chạy tiếp khi bị gián đoạn.")
    r.h2("3.2. Các vấn đề tái lập gặp phải")
    r.table([["#", "Vấn đề", "Nguyên nhân", "Cách xử lý"],
             ["1", "Mã gọi `.cuda()` cố định; máy không có GPU", "`torch.cuda.is_available` thiếu dấu ()",
              "Vá thành `.to(device)`"],
             ["2", "Không cài được CLIP (`No module named pkg_resources`)", "setuptools ≥ 70 bỏ `pkg_resources`",
              "Ràng buộc setuptools < 70"],
             ["3", "Không có tệp nhãn `results_new.csv`; đường dẫn dữ liệu riêng của tác giả",
              "Tệp không được công bố", "Dùng bản HF parquet, tự tạo tập con có seed"],
             ["4", "`attack_untargeted.py` lỗi khi chạy", "`utils.py` đã đổi chữ ký hàm nhưng script không cập nhật",
              "Vá 5 dòng"],
             ["5", "Bài trích checkpoint `nlpconnect`, mã dùng `ydshieh`", "Không nhất quán",
              "Kiểm tra: bộ mã hoá hai checkpoint trùng trọng số"],
             ["6", "1.000 bước × 1.000 ảnh không khả thi trên CPU (≈ 0,7 s/bước)", "Máy nhóm không có GPU",
              "Chuyển sang Kaggle T4 (56 ms/bước), tập con 24 ảnh"],
             ["7", "Bản port lệch quỹ đạo mất mát so với mã gốc", "Khác số luồng CPU (4 so với 8)",
              "Cố định 4 luồng → trùng khớp từng bit"]],
            [0.8, 5.4, 4.8, 5.0], "Tóm tắt các vấn đề tái lập (chi tiết trong tài liệu kèm theo)", size=10.5,
            align=["center", "left", "left", "left"])
    r.para("Đáng chú ý nhất là vấn đề 4: một trong hai script chính của kho mã không chạy được nếu không sửa, cho thấy "
           "kho mã đã được chỉnh sửa sau khi chạy thực nghiệm của bài (script có định hướng mặc định dùng mô hình BLIP, "
           "không phải ViT-GPT2 như bài). Danh sách đầy đủ 14 vấn đề nằm trong tài liệu kèm theo.")

    r.h2("3.3. Kiểm chứng tương đương mã nguồn")
    u, t = upc["untargeted"], upc["targeted"]
    r.para("Để bảo đảm khác biệt về kết quả không đến từ việc nhóm viết lại thuật toán, nhóm chạy mã gốc (chỉ vá phần "
           "thiết bị và đường dẫn) và bản port trên cùng ảnh trong 40 bước rồi so sánh hàm mất mát ở từng bước. Với 4 "
           f"luồng CPU, tấn công không định hướng cho độ lệch tối đa {vn(u['max_abs_diff'], 1)} – trùng khớp từng bit – và "
           f"cùng chú thích cuối \"{u['our_after'][0]}\". Với tấn công có định hướng, hai bên cho cùng chú thích cuối "
           f"(\"{t['our_after'][0]}\"); hàm mất mát lệch tối đa {vn(t['max_abs_diff'])} vì mã gốc tính vector đặc trưng "
           "của ảnh đích trong một batch 2 ảnh, khiến sai số làm tròn khác đi ở chữ số thứ bảy.")
    r.para("Trong lần thử đầu, khi bản port dùng 8 luồng, quỹ đạo mất mát bắt đầu lệch từ bước thứ hai (khoảng 10⁻⁶) và "
           "chú thích cuối khác hẳn. Nguyên nhân là phép cộng số thực dấu phẩy động không có tính kết hợp (Goldberg, "
           "1991): đổi số luồng làm đổi thứ tự cộng trong phép nhân ma trận. Ở các bước đầu, Adam cập nhật gần như theo "
           "dấu của gradient, nên sai lệch rất nhỏ ở những thành phần gần 0 bị khuếch đại thành nhiễu khác hẳn. Như vậy, "
           "kết quả từng ảnh của tấn công này không chỉ phụ thuộc seed mà còn phụ thuộc phần cứng và cấu hình luồng.")

    r.h2("3.4. Ngân sách tính toán và thí nghiệm hội tụ")
    sps = np.mean([c["s_per_step"] for c in conv])
    r.para("Trên CPU của máy nhóm, mỗi bước tối ưu (lan truyền xuôi và ngược qua ViT-B/16) mất khoảng 0,7 giây; cấu "
           "hình của bài gốc (1.000 bước × 1.000 ảnh × 4 ε × 2 kịch bản, khoảng 8 triệu bước) sẽ cần hơn hai tháng. Trên "
           f"GPU T4 của Kaggle, một bước mất {vn(sps * 1000, 0)} ms và một lượt tấn công 1.000 bước kèm đánh giá mất khoảng "
           "55 giây. Toàn bộ 288 lượt 1.000 bước, 192 lượt 100 bước và phần đánh giá chuyển giao cần 4,7 giờ GPU, tức "
           "khoảng 3 giờ thực trên hai GPU chạy song song. Hình 2 là thí nghiệm hội tụ trên hai ảnh (ε = 0,05 và 0,3) và một cặp có định hướng, "
           "ghi lại chú thích ở các mốc từ 10 đến 1.000 bước.")
    r.figure(os.path.join(FIG, "convergence.png"), "Hàm mất mát và độ tương đồng giữa chú thích đối kháng với tham "
             "chiếu theo số bước tối ưu (GPU T4; đường nét đứt: ngưỡng τ = 0,7)", 15.5)
    r.para("Chú thích đã đổi nghĩa từ bước 10 (độ tương đồng với chú thích gốc khoảng 0,5) và dao động trong khoảng "
           "0,36–0,6 suốt phần còn lại, dù hàm mất mát tiếp tục giảm tới khoảng bước 400. Phần giảm sau đó chủ yếu "
           "đến từ số hạng ℓ₂ khi nhiễu được thu nhỏ, còn tốc độ học bị bộ điều độ hạ xuống 10⁻⁴ hoặc thấp hơn. Ở cặp có "
           "định hướng, chú thích chạm ngưỡng 0,9 với chú thích đích ở bước 50–75 rồi trượt lại 0,78 và giữ nguyên tới "
           "bước 1.000: hàm mất mát không đơn điệu theo đúng mục tiêu của kẻ tấn công, vì nó đo khoảng cách trên "
           "`pooler_output` chứ không đo chú thích. Mục 4.4 so sánh định lượng 100 và 1.000 bước trên toàn bộ tập ảnh.")


# ============================================================================= helpers for chapter 4
def recs(tag):
    return load(tag)


def by_eps(rs, eps):
    return [r for r in rs if r["eps"] == eps]


def msd(v, d=3):
    v = np.asarray(v, dtype=float)
    return f"{vn(v.mean(), d)} ± {vn(v.std(ddof=1), d)}"


def seed_sd(rs, key):
    m = [np.mean([r[key] for r in rs if r["seed"] == s]) for s in sorted({r["seed"] for r in rs})]
    return float(np.std(m, ddof=1))


def succ(r):
    return r["ts_orig_adv"] < 0.7 if r["mode"] == "untargeted" else r["ts_target_adv"] >= 0.9


def pct(xs):
    xs = list(xs)
    return f"{vn(100 * np.mean(xs), 1)}% ({sum(xs)}/{len(xs)})"


def pval(p):
    return "< 0,001" if p < 0.001 else vn(p, 3)


EPS = [0.05, 0.1, 0.2, 0.3]
EPS_VN = {0.05: "0,05", 0.1: "0,1", 0.2: "0,2", 0.3: "0,3"}


# ============================================================================= chapter 4
def chapter4(r):
    from_paper = __import__("isdp.paper_ref", fromlist=["PAPER"]).PAPER
    U, T = recs("main_untargeted"), recs("main_targeted")
    X = json.load(open(os.path.join(ROOT, "results/extra_stats.json")))
    tests = X["tests"]

    r.h1("Chương 4 – KẾT QUẢ VÀ THẢO LUẬN", center=True)
    r.para("Trừ khi ghi khác, mỗi ô trong các bảng là trung bình ± độ lệch chuẩn trên 24 ảnh (3 seed × 8 ảnh), cùng tập "
           "ảnh cho mọi ε; \"độ lệch giữa seed\" là độ lệch chuẩn của 3 giá trị trung bình theo seed. Toàn bộ số liệu "
           "truy được về `results/<thực nghiệm>/records.jsonl` qua `scripts/summarize.py` và `scripts/extra_stats.py`.")

    # ---------------------------------------------------------------- 4.1 untargeted
    r.h2("4.1. Tấn công không định hướng (claim C1, C2)")
    rows = [["ε", "Bài gốc: No Attack", "Bài gốc: Attack", "Tái lập: No Attack", "Tái lập: Attack", "Mức giảm (tái lập)",
             "Độ lệch giữa seed"]]
    for e in EPS:
        p = from_paper["untargeted"][e]
        rs = by_eps(U, e)
        b, a = [x["clip_up_before"] for x in rs], [x["clip_up_after"] for x in rs]
        rows.append([EPS_VN[e], f"{vn(p[0])} ± {vn(p[1])}", f"{vn(p[2])} ± {vn(p[3])}", msd(b), msd(a),
                     vn(np.mean(a) - np.mean(b)), vn(seed_sd(rs, "clip_up_after"))])
    r.table(rows, [1.2, 2.6, 2.6, 2.6, 2.6, 2.2, 2.2], "CLIP score theo đúng cách tính của mã gốc – tấn công không định "
            "hướng (số liệu bài gốc lấy từ Bảng 1 của Lapid và Sipper, 2023)", size=10)
    r.figure(os.path.join(FIG, "table1_untargeted.png"), "So sánh CLIP score của bài gốc và của tái lập – tấn công không "
             "định hướng (thanh lỗi: độ lệch chuẩn trên 24 ảnh)", 12.5)
    u05 = by_eps(U, 0.05)
    r.para(f"Với cùng cách tính của mã gốc, tấn công làm CLIP score giảm từ {vn(np.mean([x['clip_up_before'] for x in u05]))} "
           f"xuống {vn(np.mean([x['clip_up_after'] for x in u05]))} ở ε = 0,05, so với 0,273 xuống 0,166 trong bài gốc. Giá "
           "trị sau tấn công của nhóm nằm trong khoảng 0,162–0,166 ở cả bốn mức ε, trùng với khoảng 0,155–0,189 của bài gốc "
           "trong phạm vi một độ lệch chuẩn. Độ lệch giữa các seed (≤ 0,010) nhỏ hơn nhiều so với độ lệch giữa các ảnh "
           "(≈ 0,03), nên kết luận không phụ thuộc vào cách chọn tập con. **Claim C1 tái lập được.**")
    r.para("Một khác biệt đáng chú ý: cột \"No Attack\" của bài gốc thay đổi từ 0,273 đến 0,364 giữa các mức ε, dù đại "
           "lượng này đo trên ảnh chưa bị tấn công và lẽ ra không phụ thuộc ε. Trong tái lập, cột này là hằng số (0,301) "
           "vì cùng 24 ảnh được dùng cho mọi ε. Chọn mẫu ngẫu nhiên không giải thích được chênh lệch này: với 1.000 ảnh và độ "
           "lệch chuẩn 0,03, sai số chuẩn của trung bình chỉ khoảng 0,001, nhỏ hơn nhiều so với mức chênh 0,09. Các lần "
           "chạy của bài gốc vì vậy có thể khác nhau ở một yếu tố khác (tập ảnh, tiền xử lý hoặc phiên bản mã) mà bài "
           "không nêu, nên không thể so sánh trực tiếp các mức ε trong Bảng 1 gốc với nhau.")

    rows = [["ε", "CLIP(x, y_gt)", "CLIP(x, ŷ_adv)", "Thành công (TS < 0,7)", "PSNR (dB)", "SSIM", "‖δ‖∞ (/255)"]]
    for e in EPS:
        rs = by_eps(U, e)
        rows.append([EPS_VN[e], msd([x["clip_x_gt"] for x in rs]), msd([x["clip_x_advcap"] for x in rs]),
                     pct(succ(x) for x in rs), msd([x["psnr"] for x in rs], 1), msd([x["ssim"] for x in rs]),
                     str(max(x["linf_255"] for x in rs))])
    r.table(rows, [1.2, 2.6, 2.6, 3.0, 2.3, 2.3, 2.0], "Độ đo hiệu chỉnh trên ảnh PNG 8-bit – tấn công không định hướng",
            size=10)
    xo = np.mean([x["clip_x_orig"] for x in u05])
    xg = np.mean([x["clip_x_gt"] for x in u05])
    fp = X["main_untargeted_float_vs_png"]
    r.para(f"Độ đo hiệu chỉnh cho cùng kết luận. Chú thích đối kháng chỉ còn khớp với ảnh gốc ở mức CLIP "
           f"{vn(np.mean([x['clip_x_advcap'] for x in u05]))}, thấp hơn nhiều so với {vn(xg)} của chú thích do người viết, và "
           f"{pct(succ(x) for x in u05).split(' ')[0]} số ảnh có chú thích bị đổi nghĩa (TS < 0,7) ở mọi ε. Về lo ngại "
           f"(i) ở Mục 2.4: thay chú thích người viết bằng chú thích của mô hình chỉ làm CLIP score giảm từ {vn(xg)} xuống "
           f"{vn(xo)}, tức khoảng 6% mức giảm do tấn công; phần còn lại là tác dụng thật của nhiễu. Lưu ảnh thành PNG 8-bit "
           "đổi chú thích cụ thể ở 33–38% số ảnh so với khi đánh giá trên tensor số thực như mã gốc, nhưng tỷ lệ thành công "
           f"gần như không đổi ({vn(100 * fp['0.05']['float'], 1)}% trên tensor so với {vn(100 * fp['0.05']['png'], 1)}% trên "
           "PNG ở ε = 0,05). Ảnh đối kháng có PSNR khoảng 46 dB và SSIM 0,99 – mắt thường không phân biệt được.")
    r.figure(os.path.join(FIG, "examples_untargeted.png"), "Ví dụ tấn công không định hướng ở ε = 0,05 (trái: ảnh gốc "
             "và chú thích; phải: ảnh đối kháng và chú thích)", 9.0)

    P = X["main_untargeted_perturbation"]
    rows = [["ε", "Giới hạn ‖δ‖∞ (/255)", "‖δ‖∞ thực tế lớn nhất (/255)", "Tỷ lệ điểm ảnh chạm giới hạn",
             "|δ| trung bình (/255)", "Thành công"]]
    for e in EPS:
        q = P[str(e)]
        rows.append([EPS_VN[e], vn(q["bound_255"], 1), str(q["linf_max_255"]),
                     f"{vn(100 * q['frac_pixels_at_bound'], 3)}%", vn(q["mean_abs_255"], 2),
                     pct(succ(x) for x in by_eps(U, e)).split(" ")[0]])
    r.table(rows, [1.2, 3.0, 3.4, 3.2, 2.8, 2.4], "Ràng buộc ε có thực sự hoạt động? (ảnh PNG, tấn công không định hướng)",
            size=10)
    r.para("Bài gốc nhận xét rằng tăng ε không làm CLIP score giảm thêm và giả thuyết rằng nhiễu lớn tạo ra méo ảnh khiến "
           "mô hình \"thận trọng\" hơn. Tái lập xác nhận hiện tượng: CLIP score sau tấn công gần như bằng nhau ở bốn mức ε và "
           f"tỷ lệ thành công không đổi. Tuy nhiên Bảng {r.tab_no} cho thấy một lời giải thích đơn giản hơn: nhiễu thực tế hầu như "
           "không bao giờ chạm giới hạn ε. Trung bình mỗi điểm ảnh chỉ thay đổi khoảng 0,8/255; ở ε = 0,05 chỉ 0,6% điểm "
           "ảnh chạm biên, còn ở ε ≥ 0,2 không điểm ảnh nào chạm biên và kết quả ở ε = 0,2 và ε = 0,3 trùng khớp từng chú "
           "thích. Nguyên nhân là số hạng λ‖δ‖₂ kéo nhiễu về nhỏ trong khi mục tiêu cosine đã bão hoà sớm. Như vậy ε trong "
           "thiết lập của bài gốc gần như không phải là tham số điều khiển, và không cần đến giả thuyết về mô hình "
           "\"thận trọng\". **Claim C2 tái lập được về hiện tượng, nhưng lời giải thích của bài không được ủng hộ.**")

    # ---------------------------------------------------------------- 4.2 targeted
    r.h2("4.2. Tấn công có định hướng (claim C3)")
    rows = [["ε", "Bài gốc: No Attack", "Bài gốc: Attack", "Tái lập: No Attack", "Tái lập: Attack", "Mức giảm (tái lập)",
             "Độ lệch giữa seed"]]
    for e in EPS:
        p = from_paper["targeted"][e]
        rs = by_eps(T, e)
        b, a = [x["clip_up_before"] for x in rs], [x["clip_up_after"] for x in rs]
        rows.append([EPS_VN[e], f"{vn(p[0])} ± {vn(p[1])}", f"{vn(p[2])} ± {vn(p[3])}", msd(b), msd(a),
                     vn(np.mean(a) - np.mean(b)), vn(seed_sd(rs, "clip_up_after"))])
    r.table(rows, [1.2, 2.6, 2.6, 2.6, 2.6, 2.2, 2.2], "CLIP score theo cách tính của mã gốc – tấn công có định hướng "
            "(số liệu bài gốc lấy từ Bảng 1 của Lapid và Sipper, 2023)", size=10)
    rows = [["ε", "CLIP(x, ŷ_adv)", "TS(ŷ_đích, ŷ_adv)", "Thành công (TS ≥ 0,9)", "Trùng khớp tuyệt đối", "PSNR (dB)", "SSIM"]]
    for e in EPS:
        rs = by_eps(T, e)
        rows.append([EPS_VN[e], msd([x["clip_x_advcap"] for x in rs]), msd([x["ts_target_adv"] for x in rs]),
                     pct(succ(x) for x in rs), pct(x["exact_target"] for x in rs), msd([x["psnr"] for x in rs], 1),
                     msd([x["ssim"] for x in rs])])
    r.table(rows, [1.2, 2.6, 2.8, 3.0, 2.8, 2.3, 2.1], "Độ đo hiệu chỉnh – tấn công có định hướng", size=10)
    t05 = by_eps(T, 0.05)
    r.para(f"Theo cách tính của mã gốc, CLIP score giảm từ {vn(np.mean([x['clip_up_before'] for x in t05]))} xuống "
           f"{vn(np.mean([x['clip_up_after'] for x in t05]))} ở ε = 0,05 (bài gốc: 0,261 xuống 0,161). Mức giảm của nhóm "
           "(khoảng 0,10 ở mọi ε) tương đương bài gốc ở ε = 0,05, lớn hơn ở ε = 0,2 (bài gốc: 0,073) và nhỏ hơn ở ε = 0,1 "
           "và 0,3 (bài gốc: 0,162 và 0,152); giá trị thấp nhất 0,134 của bài gốc không đạt được. Quan trọng hơn, CLIP score "
           "không đo điều mà claim C3 tuyên bố. Khi đo trực tiếp chú thích, mô hình sinh đúng nguyên văn chú thích đích "
           f"chỉ ở {pct(x['exact_target'] for x in t05)} số cặp ở ε = 0,05 và tối đa 12,5% ở ε lớn hơn; tính theo ngữ nghĩa "
           f"(TS ≥ 0,9) tỷ lệ thành công là 33–42%. Độ tương đồng trung bình với chú thích đích là "
           f"{vn(np.mean([x['ts_target_adv'] for x in t05]))}: chú thích thường bị kéo về cùng chủ đề với ảnh đích (Hình {r.fig_no + 1}) "
           "nhưng không trùng khớp. **Claim C3 chỉ tái lập được một phần**: tấn công có định hướng hoạt động, song nhận định "
           "\"thường sinh đúng chú thích đích\" không được xác nhận trên tập ảnh của nhóm.")
    r.figure(os.path.join(FIG, "examples_targeted.png"), "Ba cặp có định hướng thành công nhất ở ε = 0,05 (trái: ảnh gốc; "
             "giữa: ảnh đích; phải: ảnh đối kháng)", 13.0)

    # ---------------------------------------------------------------- 4.3 transfer
    r.h2("4.3. Chuyển giao sang mô hình được triển khai (claim C4)")
    ck = X["checkpoints"]
    r.para("Bài gốc dùng dịch vụ suy luận của Hugging Face cho checkpoint `nlpconnect/vit-gpt2-image-captioning` để "
           "chứng minh tấn công \"chuyển giao\" sang hệ thống được triển khai. Nhóm không gửi ảnh đối kháng tới dịch vụ "
           "của bên thứ ba mà chạy cục bộ đúng checkpoint đó. Kết quả trùng khớp hoàn toàn: tỷ lệ thành công bằng nhau ở "
           f"mọi ε và {vn(100 * ck['main_untargeted_same_adv_caption'], 0)}% ảnh đối kháng cho cùng một chú thích. Lý do được "
           f"tìm thấy khi so sánh trọng số: hai checkpoint có {ck['n_tensors']} tensor và không tensor nào khác nhau, kể cả "
           "bộ giải mã GPT-2. Nói cách khác, mô hình trong mã của tác giả và mô hình được triển khai là một. Thí nghiệm "
           "Hugging Face của bài gốc vì vậy không kiểm tra chuyển giao, và cũng không kiểm tra tính \"độc lập với mô hình "
           "ngôn ngữ\" vì bộ giải mã không đổi. **Claim C4 tái lập được về số liệu nhưng bằng chứng không hỗ trợ điều được "
           "tuyên bố.** Mở rộng E2 (Mục 4.5) kiểm tra chuyển giao thật sự, khi kẻ tấn công không có đúng bộ mã hoá.")

    # ---------------------------------------------------------------- 4.4 differences
    r.h2("4.4. Phân tích nguyên nhân sai khác")
    rows = [["Đối chứng", "Kịch bản", "Thành công: gốc", "Thành công: đối chứng", "TS trung bình: gốc → đối chứng",
             "p (kiểm định Wilcoxon)", "Chú thích trùng gốc"]]
    def ctrl_row(name, mode, tag, base, key, test_key, e):
        a, b = by_eps(recs(base), e), by_eps(recs(tag), e)
        keys = {(x["seed"], x["file"]) for x in b}
        a = [x for x in a if (x["seed"], x["file"]) in keys]
        bm = {(x["seed"], x["file"]): x["pred_adv_png"] for x in a}
        t = tests[test_key][str(e)]
        return [name, mode, pct(succ(x) for x in a).split(" ")[0], pct(succ(x) for x in b).split(" ")[0],
                f"{vn(t['base_mean'])} → {vn(t['variant_mean'])}", pval(t["p_wilcoxon"]),
                pct(x["pred_adv_png"] == bm[(x["seed"], x["file"])] for x in b).split(" ")[0]]
    rows.append(ctrl_row("100 bước (GPU)", "Không định hướng, ε = 0,05", "ctrl_steps100_untargeted", "main_untargeted",
                         "ts_orig_adv", "steps100_untargeted_ts", 0.05))
    rows.append(ctrl_row("100 bước (GPU)", "Có định hướng, ε = 0,05", "ctrl_steps100_targeted", "main_targeted",
                         "ts_target_adv", "steps100_targeted_ts", 0.05))
    rows.append(ctrl_row("CPU thay GPU (100 bước)", "Không định hướng, ε = 0,05", "cpu_steps100_untargeted",
                         "ctrl_steps100_untargeted", "ts_orig_adv", "cpu_vs_gpu_ts", 0.05))
    r.table(rows, [2.6, 2.9, 1.8, 2.0, 2.6, 2.1, 1.8], "Thí nghiệm đối chứng: số bước tối ưu và phần cứng", size=9.5,
            note="Ghi chú: đối chứng CPU dùng 19 ảnh đã chạy xong trên CPU trước khi chuyển sang GPU.")
    ps = tests["steps100_untargeted_psnr"]["0.05"]
    r.para("Bốn yếu tố giải thích phần lớn sai khác giữa tái lập và bài gốc:")
    r.bullets([
        "**Độ đo.** CLIP score của mã gốc so ảnh gốc với chú thích người viết nhưng so ảnh đối kháng với chú thích máy, "
        "và đưa ảnh vào CLIP sai tiền xử lý. Ảnh hưởng về độ lớn là nhỏ (Mục 4.1), nhưng độ đo này không phân biệt được "
        "một tấn công có định hướng thành công với một chú thích chỉ đơn giản là sai – lý do C3 trông mạnh hơn thực tế.",
        "**Điều kiện chạy không đồng nhất trong bài gốc.** Cột \"No Attack\" dao động 0,09 giữa các ε, quá lớn để là nhiễu "
        "chọn mẫu với 1.000 ảnh (Mục 4.1); nguyên nhân không xác định được từ bài hay mã. Tái lập dùng cùng ảnh cho mọi ε nên "
        "so sánh theo ε là so sánh cặp.",
        "**Ngân sách bước.** Giảm từ 1.000 xuống 100 bước không làm thay đổi tỷ lệ thành công hay độ tương đồng chú thích "
        f"(p > 0,05 ở mọi ε, Bảng {r.tab_no}); 1.000 bước chỉ làm nhiễu nhỏ hơn (PSNR {vn(ps['variant_mean'], 1)} → "
        f"{vn(ps['base_mean'], 1)} dB, p {pval(ps['p_wilcoxon'])}). Tuy vậy, chú thích cụ thể thay đổi ở 83–96% ảnh không "
        "định hướng và 46–63% cặp có định hướng: kết luận tổng hợp ổn định, còn từng chú thích thì không.",
        "**Phần cứng và số học dấu phẩy động.** Cùng cấu hình 100 bước, cùng ảnh, chạy trên CPU và GPU cho 0% chú thích "
        "trùng nhau nhưng tỷ lệ thành công và độ tương đồng trung bình không khác biệt có ý nghĩa. Kết quả từng ảnh của "
        "tấn công này vì vậy không tái lập được tới từng chú thích giữa các máy, chỉ các thống kê tổng hợp mới tái lập "
        "được – một điểm mà ví dụ minh hoạ trong bài gốc (Hình 3–5) không thể được kiểm chứng.",
    ])

    # ---------------------------------------------------------------- 4.5 extensions
    r.h2("4.5. Kết quả mở rộng")
    r.h3("E1 – Tấn công vào đặc trưng mà bộ giải mã thực sự đọc")
    E1u, E1t = recs("ext_tokens_untargeted"), recs("ext_tokens_targeted")
    rows = [["Kịch bản (ε = 0,05)", "Đặc trưng", "Thành công", "CLIP(x, ŷ_adv)", "TS với tham chiếu", "PSNR (dB)"]]
    for name, base, var, key in (("Không định hướng", by_eps(U, 0.05), E1u, "ts_orig_adv"),
                                 ("Có định hướng", t05, E1t, "ts_target_adv")):
        for feat, rs in (("pooler_output (gốc)", base), ("last_hidden_state", var)):
            rows.append([name, feat, pct(succ(x) for x in rs), msd([x["clip_x_advcap"] for x in rs]),
                         msd([x[key] for x in rs]), msd([x["psnr"] for x in rs], 1)])
    r.table(rows, [3.0, 3.4, 2.6, 2.6, 2.6, 2.2], "Mở rộng E1: đổi đặc trưng bị tấn công", size=10)
    a, b, c = tests["E1_untargeted_ts"]["0.05"], tests["E1_targeted_ts"]["0.05"], tests["E1_untargeted_psnr"]["0.05"]
    r.para("Giả thuyết là tấn công vào `last_hidden_state` – chuỗi token mà GPT-2 đọc qua cross-attention – sẽ hiệu quả "
           "hơn tấn công vào `pooler_output` mà bộ giải mã bỏ qua. Kết quả đi đúng hướng nhưng yếu: tỷ lệ thành công tăng "
           "từ 95,8% lên 100% (không định hướng) và từ 41,7% lên 50% (có định hướng), độ tương đồng với tham chiếu dịch "
           f"chuyển theo hướng có lợi cho kẻ tấn công, nhưng không có ý nghĩa thống kê với 24 cặp (p = {pval(a['p_wilcoxon'])} "
           f"và {pval(b['p_wilcoxon'])}). Đổi lại, nhiễu lớn hơn rõ rệt (PSNR giảm {vn(c['base_mean'] - c['variant_mean'], 1)} "
           f"dB, p {pval(c['p_wilcoxon'])}). Việc tấn công vào pooler vẫn hiệu quả là do token CLS được tạo ra từ cùng "
           "các lớp attention như mọi token khác: đẩy CLS đi xa kéo theo toàn bộ chuỗi biểu diễn thay đổi. Giả thuyết E1 "
           "chưa được xác nhận với cỡ mẫu hiện tại.")

    r.h3("E2 – Kẻ tấn công chỉ có bộ mã hoá công khai")
    E2 = recs("ext_surrogate_untargeted")
    rows = [["ε", "Bộ mã hoá dùng để tối ưu", "Thành công", "CLIP(x, ŷ_adv)", "TS(ŷ_gốc, ŷ_adv)", "PSNR (dB)"]]
    for e in (0.05, 0.1):
        for name, rs in (("ViT-GPT2 (đã tinh chỉnh) – giả định gốc", by_eps(U, e)),
                         ("ViT-in21k công khai (chưa tinh chỉnh)", by_eps(E2, e))):
            rows.append([EPS_VN[e], name, pct(succ(x) for x in rs), msd([x["clip_x_advcap"] for x in rs]),
                         msd([x["ts_orig_adv"] for x in rs]), msd([x["psnr"] for x in rs], 1)])
    r.table(rows, [1.2, 5.6, 2.6, 2.6, 2.6, 2.0], "Mở rộng E2: khi kẻ tấn công biết ít hơn giả định", size=10)
    e2 = tests["E2_ts"]["0.05"]
    r.para("Bộ mã hoá của ViT-GPT2 là ViT-in21k được tinh chỉnh tiếp: 198/200 tensor đã thay đổi (chỉ hai tensor của "
           "pooler giữ nguyên, Mục 1.1). Nếu kẻ tấn công chỉ có bản công khai trước tinh chỉnh – tình huống thực tế hơn khi "
           "hệ thống đích không công bố trọng số – tỷ lệ thành công giảm từ 95,8% xuống 37,5% (ε = 0,05) và 45,8% (ε = 0,1); "
           f"độ tương đồng chú thích tăng từ {vn(e2['base_mean'])} lên {vn(e2['variant_mean'])} (p {pval(e2['p_wilcoxon'])}). "
           "Tấn công vẫn chuyển giao được một phần, nhưng sức mạnh của nó phụ thuộc lớn vào giả định kẻ tấn công có đúng "
           "trọng số bộ mã hoá – điều mà bài gốc không thảo luận.")

    r.h3("E3 – Độ bền của nhiễu trước biến đổi ảnh khi triển khai")
    TU = load("main_untargeted", "transfer.jsonl")
    TT = load("main_targeted", "transfer.jsonl")
    D = X["defence_clean_drift"]
    names = {"none": "Không biến đổi", "jpeg75": "JPEG chất lượng 75", "jpeg50": "JPEG chất lượng 50",
             "blur1": "Làm mờ Gauss σ = 1", "resize0.5": "Thu nhỏ 0,5× rồi phóng lại"}
    rows = [["Biến đổi", "Không định hướng: thành công (ε = 0,05)", "Không định hướng: thành công (ε = 0,3)",
             "Có định hướng: thành công (ε = 0,05)", "Ảnh sạch: TS với chú thích gốc", "Ảnh sạch: đổi nghĩa"]]
    for tf in ("none", "jpeg75", "jpeg50", "blur1", "resize0.5"):
        def sr(TX, e, mode):
            rs = [t for t in TX if t["model"] == "victim" and t["transform"] == tf and t["eps"] == e]
            return pct((t["ts_ref_adv"] < 0.7) if mode == "u" else (t["ts_ref_adv"] >= 0.9) for t in rs).split(" ")[0]
        rows.append([names[tf], sr(TU, 0.05, "u"), sr(TU, 0.3, "u"), sr(TT, 0.05, "t"),
                     vn(D[tf]["mean_ts_vs_orig"]), f"{vn(100 * D[tf]['frac_semantic_change'], 1)}%"])
    r.table(rows, [3.6, 2.6, 2.6, 2.6, 2.3, 2.1], "Mở rộng E3: tỷ lệ tấn công thành công sau các biến đổi ảnh thường "
            "gặp và chi phí trên ảnh sạch", size=10)
    r.para("Các biến đổi rẻ tiền mà nhiều nền tảng áp dụng mặc định khi nhận ảnh tải lên gần như vô hiệu hoá tấn công: "
           "nén JPEG chất lượng 50 đưa tỷ lệ thành công không định hướng về 0%, JPEG 75, làm mờ hoặc thu nhỏ ảnh còn "
           "12–21%, và không cặp có định hướng nào còn thành công sau bất kỳ biến đổi nào. Chi phí trên ảnh sạch thấp: chú "
           "thích của ảnh sạch sau biến đổi vẫn giữ nghĩa (độ tương đồng trung bình 0,92–0,97, tối đa 4,2% đổi nghĩa). Cần "
           "lưu ý đây là đánh giá với kẻ tấn công không thích nghi; Athalye và cộng sự (2018) đã chỉ ra các phòng thủ biến "
           "đổi đầu vào thường bị vượt qua khi kẻ tấn công đưa phép biến đổi vào vòng tối ưu (ví dụ kỹ thuật EOT). Kết quả "
           "E3 vì vậy nói rằng tấn công *nguyên bản* của bài gốc rất mong manh trong môi trường triển khai thực, chứ "
           "không nói rằng JPEG là một phòng thủ đủ mạnh.")
    r.figure(os.path.join(FIG, "success_rate.png"), "Tỷ lệ tấn công thành công theo ε cho các cấu hình chính, mở rộng "
             "và đối chứng (không định hướng: TS < 0,7; có định hướng: TS ≥ 0,9)", 12.5)

    # ---------------------------------------------------------------- 4.6 verdict
    r.h2("4.6. Tổng hợp kết luận từng claim")
    r.table([["Claim", "Kết luận", "Bằng chứng chính"],
             ["C1", "Tái lập được", "CLIP score sau tấn công 0,162–0,166 (bài gốc 0,155–0,189); 95,8% ảnh bị đổi nghĩa; PSNR ≈ 46 dB"],
             ["C2", "Tái lập được hiện tượng; lời giải thích không được ủng hộ",
              "Kết quả không đổi theo ε vì nhiễu không chạm giới hạn ε (0% điểm ảnh ở ε ≥ 0,2), không phải do mô hình \"thận trọng\""],
             ["C3", "Tái lập một phần", "CLIP score giảm ≈ 0,10 nhưng chỉ 4–12,5% trùng khớp chú thích đích, 33–42% đạt TS ≥ 0,9"],
             ["C4", "Số liệu tái lập được; bằng chứng không hỗ trợ tuyên bố",
              "Checkpoint \"triển khai\" trùng 100% trọng số với mô hình bị tấn công; với bộ mã hoá công khai thành công chỉ còn 37,5–45,8%"]],
            [1.4, 4.4, 10.2], "Tổng hợp kết quả kiểm chứng bốn claim", size=10.5, align=["center", "left", "left"])

    # ---------------------------------------------------------------- 4.7 security
    r.h2("4.7. Ý nghĩa an toàn, bảo mật thực tế")
    r.bullets([
        "**Rủi ro có thật khi bộ mã hoá bị lộ hoặc được dùng lại nguyên bản.** Khi kẻ tấn công có đúng trọng số bộ mã hoá – "
        "trường hợp phổ biến khi hệ thống dùng thẳng một checkpoint công khai như ViT-GPT2 – chỉ cần khoảng một phút GPU "
        "mỗi ảnh để làm sai lệch chú thích của hầu hết ảnh với nhiễu không nhìn thấy. Đây là lập luận cho việc coi trọng "
        "số mô hình được triển khai như một tài sản cần bảo vệ, và tránh dùng nguyên trạng checkpoint công khai cho chức "
        "năng an ninh.",
        "**Tinh chỉnh riêng làm giảm đáng kể rủi ro.** Kết quả E2 cho thấy một bộ mã hoá được tinh chỉnh khác với bản công "
        "khai đã đủ để giảm hơn một nửa tỷ lệ thành công của kẻ tấn công không có trọng số đó.",
        "**Tiền xử lý đầu vào là lớp phòng thủ rẻ và hiệu quả trước tấn công không thích nghi.** Nén lại ảnh tải lên (JPEG) "
        "gần như loại bỏ tấn công này với chi phí nhỏ cho chất lượng chú thích; tuy nhiên cần kiểm tra thêm với kẻ tấn "
        "công thích nghi trước khi dựa vào nó.",
        "**Đánh giá tấn công cần đo trên đầu ra thực và định dạng thực.** CLIP score trên tensor số thực có thể khiến một "
        "tấn công có định hướng trông thành công hơn thực tế; các báo cáo an ninh nên đo trực tiếp hành vi của hệ thống "
        "(chú thích) trên ảnh ở đúng định dạng được gửi đi.",
    ])


# ============================================================================= conclusion
def conclusion(r):
    r.h1("PHẦN KẾT LUẬN")
    r.h2("1. Kết quả đạt được")
    r.para("Nhóm đã dựng lại thực nghiệm của Lapid và Sipper (2023) từ mã nguồn công khai, sửa các lỗi khiến mã không "
           "chạy được, kiểm chứng bản port với mã gốc và chạy lại Bảng 1 với 1.000 bước tối ưu trên 24 "
           "ảnh, 3 seed. Kết quả chính của bài – tấn công không định hướng làm giảm mạnh CLIP score với nhiễu không nhìn "
           "thấy – tái lập được với số liệu rất sát bài gốc. Ba tuyên bố còn lại chỉ đứng vững một phần: kết quả không phụ "
           "thuộc ε vì ràng buộc ε gần như không hoạt động; tấn công có định hướng hiếm khi tạo đúng chú thích đích; và "
           "thí nghiệm \"chuyển giao sang Hugging Face\" thực chất chạy lại cùng một mô hình. Các mở rộng cho thấy tấn công "
           "phụ thuộc mạnh vào việc kẻ tấn công có đúng trọng số bộ mã hoá và bị vô hiệu hoá bởi nén JPEG thông thường.")
    r.h2("2. Khuyến nghị cho tác giả gốc")
    r.bullets([
        "Sửa `attack_untargeted.py` cho khớp với `utils.py`, bỏ các đường dẫn cố định và công bố danh sách ảnh (hoặc "
        "tệp `results_new.csv`) cùng seed đã dùng.",
        "Dùng cùng tập ảnh cho mọi ε và báo cáo tỷ lệ thành công dựa trên chú thích (kèm tỷ lệ trùng khớp chú thích đích) "
        "bên cạnh CLIP score; tính CLIP score với tiền xử lý chuẩn và trên ảnh 8-bit.",
        "Nêu rõ ε được tính trong không gian đã chuẩn hoá (ε = 0,05 tương ứng khoảng 6/255) và báo cáo độ lớn nhiễu "
        "thực tế, vì ràng buộc ε không hoạt động ở các giá trị lớn.",
        "Làm rõ rằng checkpoint trên Hugging Face trùng với checkpoint trong mã; thử chuyển giao sang bộ mã hoá hoặc bộ "
        "giải mã khác để thực sự kiểm tra tính độc lập với mô hình ngôn ngữ.",
    ])
    r.h2("3. Hạn chế của nghiên cứu")
    r.bullets([
        "Tập con 24 ảnh (thay vì 1.000) đủ để xác nhận các hiệu ứng lớn nhưng chưa đủ mạnh cho những khác biệt nhỏ như ở "
        "mở rộng E1.",
        "Ngưỡng thành công (TS < 0,7 và TS ≥ 0,9) dựa trên độ tương đồng văn bản CLIP, chưa có đánh giá bằng người.",
        "E3 chỉ đánh giá kẻ tấn công không thích nghi; chưa thử tấn công có tính đến phép biến đổi (EOT).",
        "Thí nghiệm trên dịch vụ Hugging Face của bài gốc không được lặp lại do quy định không thử nghiệm trên hệ thống "
        "của bên thứ ba.",
    ])
    r.h2("4. Hướng phát triển")
    r.bullets([
        "Mở rộng lên toàn bộ 1.000 ảnh và thêm phép kiểm định cho E1 khi có đủ tài nguyên GPU.",
        "Thử tấn công thích nghi với JPEG/làm mờ (EOT, BPDA) để đánh giá phòng thủ một cách chặt chẽ.",
        "Kiểm tra chuyển giao sang các mô hình có bộ mã hoá hoặc bộ giải mã khác (BLIP, mô hình thị giác – ngôn ngữ lớn).",
        "Kết hợp với chuỗi kiểm duyệt nội dung thực tế để đo tác động đầu cuối của chú thích bị thao túng.",
    ])


# ============================================================================= references (APA)
REFS = [
    "Aafaq, N., Akhtar, N., Liu, W., Shah, M., & Mian, A. (2023). Language model agnostic gray-box adversarial attack on "
    "image captioning. *IEEE Transactions on Information Forensics and Security, 18*, 626–638.",
    "Athalye, A., Carlini, N., & Wagner, D. (2018). Obfuscated gradients give a false sense of security: Circumventing "
    "defenses to adversarial examples. In *Proceedings of the 35th International Conference on Machine Learning* "
    "(pp. 274–283). PMLR.",
    "Carlini, N., & Wagner, D. (2017). Towards evaluating the robustness of neural networks. In *2017 IEEE Symposium on "
    "Security and Privacy* (pp. 39–57). IEEE.",
    "Chen, H., Zhang, H., Chen, P.-Y., Yi, J., & Hsieh, C.-J. (2018). Attacking visual language grounding with "
    "adversarial examples: A case study on neural image captioning. In *Proceedings of the 56th Annual Meeting of the "
    "Association for Computational Linguistics* (pp. 2587–2597). ACL.",
    "Dosovitskiy, A., Beyer, L., Kolesnikov, A., Weissenborn, D., Zhai, X., Unterthiner, T., Dehghani, M., Minderer, M., "
    "Heigold, G., Gelly, S., Uszkoreit, J., & Houlsby, N. (2021). An image is worth 16x16 words: Transformers for image "
    "recognition at scale. In *International Conference on Learning Representations*.",
    "Goldberg, D. (1991). What every computer scientist should know about floating-point arithmetic. *ACM Computing "
    "Surveys, 23*(1), 5–48.",
    "Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). Explaining and harnessing adversarial examples. In "
    "*International Conference on Learning Representations*.",
    "Hessel, J., Holtzman, A., Forbes, M., Le Bras, R., & Choi, Y. (2021). CLIPScore: A reference-free evaluation metric "
    "for image captioning. In *Proceedings of the 2021 Conference on Empirical Methods in Natural Language Processing* "
    "(pp. 7514–7528). ACL.",
    "Kingma, D. P., & Ba, J. (2015). Adam: A method for stochastic optimization. In *International Conference on "
    "Learning Representations*.",
    "Lapid, R., & Sipper, M. (2023). I see dead people: Gray-box adversarial attack on image-to-text models. In *ECML "
    "PKDD 2023 Workshop on Machine Learning and Cybersecurity*. arXiv:2306.07591.",
    "Lapid, R. (2024). *I-See-Dead-People-Gray-Box-Adversarial-Attack-on-Image-To-Text-Models* [Mã nguồn, commit "
    "e6d6967]. GitHub. https://github.com/razla/I-See-Dead-People-Gray-Box-Adversarial-Attack-on-Image-To-Text-Models",
    "LMMs-Lab. (2024). *flickr30k* [Bộ dữ liệu]. Hugging Face. https://huggingface.co/datasets/lmms-lab/flickr30k",
    "Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). Towards deep learning models resistant to "
    "adversarial attacks. In *International Conference on Learning Representations*.",
    "NLP Connect. (2022). *vit-gpt2-image-captioning* [Mô hình]. Hugging Face. "
    "https://huggingface.co/nlpconnect/vit-gpt2-image-captioning",
    "Pineau, J., Vincent-Lamarre, P., Sinha, K., Larivière, V., Beygelzimer, A., d'Alché-Buc, F., Fox, E., & Larochelle, "
    "H. (2021). Improving reproducibility in machine learning research. *Journal of Machine Learning Research, 22*(164), "
    "1–20.",
    "Plummer, B. A., Wang, L., Cervantes, C. M., Caicedo, J. C., Hockenmaier, J., & Lazebnik, S. (2015). Flickr30k "
    "Entities: Collecting region-to-phrase correspondences for richer image-to-sentence models. In *Proceedings of the "
    "IEEE International Conference on Computer Vision* (pp. 2641–2649).",
    "Radford, A., Kim, J. W., Hallacy, C., Ramesh, A., Goh, G., Agarwal, S., Sastry, G., Askell, A., Mishkin, P., Clark, "
    "J., Krueger, G., & Sutskever, I. (2021). Learning transferable visual models from natural language supervision. In "
    "*Proceedings of the 38th International Conference on Machine Learning* (pp. 8748–8763). PMLR.",
    "Radford, A., Wu, J., Child, R., Luan, D., Amodei, D., & Sutskever, I. (2019). *Language models are unsupervised "
    "multitask learners*. OpenAI.",
    "Ridnik, T., Ben-Baruch, E., Noy, A., & Zelnik-Manor, L. (2021). ImageNet-21K pretraining for the masses. In "
    "*Proceedings of the Neural Information Processing Systems Track on Datasets and Benchmarks*.",
    "Szegedy, C., Zaremba, W., Sutskever, I., Bruna, J., Erhan, D., Goodfellow, I., & Fergus, R. (2014). Intriguing "
    "properties of neural networks. In *International Conference on Learning Representations*.",
    "Wang, Z., Bovik, A. C., Sheikh, H. R., & Simoncelli, E. P. (2004). Image quality assessment: From error visibility "
    "to structural similarity. *IEEE Transactions on Image Processing, 13*(4), 600–612.",
    "Zhao, Y., Pang, T., Du, C., Yang, X., Li, C., Cheung, N.-M., & Lin, M. (2023). On evaluating adversarial robustness "
    "of large vision-language models. In *Advances in Neural Information Processing Systems 36*.",
]

ABSTRACT = {
    "abstract_vi": "Nghiên cứu tái lập tấn công đối kháng hộp xám của Lapid và Sipper (2023) lên mô hình sinh chú thích "
    "ảnh ViT-GPT2, trong đó kẻ tấn công chỉ dùng bộ mã hoá ảnh. Sau khi sửa mã nguồn và kiểm chứng bản cài đặt "
    "với mã gốc, nhóm chạy lại Bảng 1 với 1.000 bước tối ưu trên 24 ảnh Flickr30k, 3 seed. "
    "Tấn công không định hướng tái lập được: CLIP score giảm từ 0,301 xuống 0,163 (bài gốc: 0,273 xuống 0,166) và 95,8% "
    "chú thích bị đổi nghĩa với PSNR khoảng 46 dB. Ba tuyên bố khác chỉ đúng một phần: kết quả không đổi theo ε vì nhiễu "
    "hầu như không chạm giới hạn ε; tấn công có định hướng chỉ trùng khớp chú thích đích ở 4–12,5% trường hợp; và checkpoint "
    "\"triển khai\" dùng để chứng minh chuyển giao trùng hoàn toàn với mô hình bị tấn công. Mở rộng cho thấy khi kẻ tấn "
    "công chỉ có bộ mã hoá công khai, tỷ lệ thành công còn 37,5–45,8%; nén JPEG chất lượng 50 vô hiệu hoá tấn công.",
    "kw_vi": ["Tái lập", "Tấn công đối kháng", "Sinh chú thích ảnh", "ViT-GPT2", "Hộp xám"],
    "abstract_en": "This study reproduces the gray-box adversarial attack of Lapid and Sipper (2023) on the ViT-GPT2 image "
    "captioning model, in which the attacker only uses the image encoder. We fixed the public code so that it runs, "
    "checked our implementation against the original, and re-ran Table 1 with 1,000 optimisation steps "
    "on 24 Flickr30k images and 3 seeds. The untargeted attack reproduces: the CLIP score drops from 0.301 to 0.163 "
    "(paper: 0.273 to 0.166) and 95.8% of captions change meaning at a PSNR of about 46 dB. Three other claims hold only "
    "partly: results do not change with ε because the perturbation almost never reaches the ε bound; the targeted attack "
    "reproduces the exact target caption in only 4–12.5% of cases; and the \"deployed\" checkpoint used to show transfer "
    "is identical to the attacked model. Extensions show that an attacker holding only the public encoder succeeds in "
    "37.5–45.8% of cases, and JPEG compression at quality 50 brings the success rate to 0% at little cost on clean images.",
    "kw_en": ["Adversarial attack", "Gray-box", "Image captioning", "Reproducibility", "ViT-GPT2"],
}


def body(r):
    subs = [json.load(open(os.path.join(ROOT, f"data/subset/seed{s}.json"))) for s in (0, 1, 2)]
    conv = json.load(open(os.path.join(ROOT, "results/convergence_gpu1000.json")))
    upc = json.load(open(os.path.join(ROOT, "results/upstream_check.json")))
    abstract(r, ABSTRACT)
    introduction(r)
    chapter1(r)
    chapter2(r, subs)
    chapter3(r, conv, upc)
    chapter4(r)
    conclusion(r)
    r.h1("TÀI LIỆU THAM KHẢO")
    r.references(REFS)
