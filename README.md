# Gợi ý phim với LightGCN trên MovieLens 1M

Dự án so sánh bốn cách chọn 20 phim để gợi ý cho một người dùng dựa trên lịch sử đánh giá của họ. Câu hỏi chính là liệu việc truyền thông tin qua đồ thị người dùng–phim có giúp xếp các phim phù hợp lên đầu danh sách, và tầng lan truyền thứ hai của LightGCN đóng góp bao nhiêu.

Trên tập test, **LightGCN 1 tầng đạt NDCG@20 trung bình cao nhất (0,2268)**, còn **EASE tìm lại được nhiều phim yêu thích nhất trong Top-20 (Recall@20 đạt 12,40%)**.

## Dữ liệu và cách đánh giá

MovieLens 1M gồm 1.000.209 lượt đánh giá từ 6.040 người dùng. Dự án chia toàn bộ tương tác theo thời gian thành 800.164 lượt để huấn luyện, 100.024 lượt để chọn mô hình (validation) và 100.021 lượt để đánh giá cuối (test). Các tương tác cùng thời điểm thuộc cùng một tập. [Bộ dữ liệu MovieLens 1M của GroupLens](https://grouplens.org/datasets/movielens/1m/)

Một lượt chấm **4 hoặc 5 sao** được xem là tín hiệu yêu thích. Đồ thị huấn luyện có 5.396 người dùng, 3.469 phim và 463.017 cặp người dùng–phim có tín hiệu này. Khi đánh giá test, mỗi mô hình xếp hạng toàn bộ phim ứng viên sau khi loại các phim người dùng đã chấm ở train hoặc validation, kể cả phim bị chấm điểm thấp.

Kết quả dưới đây đo khả năng gợi ý cho **989 trong 1.209 người dùng xuất hiện ở test**. Mỗi người trong nhóm này đã có tương tác tích cực ở train và có ít nhất một phim yêu thích hợp lệ để đối chiếu ở test. Đây là phạm vi đánh giá *warm-start*.

## Các mô hình

| Mô hình | Cách tính điểm gợi ý |
| --- | --- |
| Most Popular | Xếp phim theo số lượt đánh giá tích cực trong train. |
| Matrix Factorization (MF-BPR) | Học vector cho người dùng và phim bằng cách ưu tiên phim được yêu thích hơn phim chưa được người đó đánh giá. |
| EASE | Học trọng số quan hệ giữa các phim từ ma trận tương tác, rồi dùng lịch sử yêu thích của từng người để chấm điểm phim ứng viên. |
| LightGCN | Lan truyền vector trên đồ thị hai phía, lấy trung bình các tầng kể cả tầng ban đầu và tính điểm bằng tích vô hướng. Dự án so sánh phiên bản 1 tầng và 2 tầng với cùng hàm mất mát BPR. |

Tham khảo kiến trúc gốc trong [LightGCN](https://arxiv.org/abs/2002.02126) và [EASE](https://arxiv.org/abs/1905.03375).

## Kết quả trên tập test

![So sánh các mô hình trên tập test](outputs/figures/test_comparison.png)

Xem [số liệu theo từng lần chạy](outputs/figures/test_metrics_by_run.csv).

| Mô hình | NDCG@20 | Recall@20 |
| --- | ---: | ---: |
| Most Popular | 0,1954 | 9,01% |
| MF-BPR | 0,2237 | 10,62% |
| EASE | 0,2253 | **12,40%** |
| LightGCN 1 tầng | **0,2268 ± 0,0030** | 11,26% ± 0,32 điểm % |
| LightGCN 2 tầng | 0,2253 ± 0,0007 | 11,15% ± 0,09 điểm % |

NDCG@20 ưu tiên các phim yêu thích xuất hiện gần đầu danh sách. Recall@20 cho biết tỷ lệ phim yêu thích hợp lệ mà danh sách 20 gợi ý tìm lại được, tính trung bình theo người dùng. Với LightGCN, bảng ghi trung bình và độ lệch chuẩn mẫu qua ba seed 42, 43, 44. Mỗi checkpoint được chọn theo NDCG@20 trên validation. MF-BPR sử dụng seed 42.

LightGCN 1 tầng nhỉnh hơn bản 2 tầng khoảng 0,00144 NDCG@20. Trong thí nghiệm này, tầng thứ hai làm tăng chi phí lan truyền mà chưa cho thấy cải thiện về thứ hạng. EASE có Recall@20 cao hơn LightGCN 1 tầng khoảng 1,14 điểm phần trăm, nên lựa chọn mô hình còn tùy vào việc ưu tiên vị trí của phim phù hợp hay số phim yêu thích tìm lại được.

## Tổ chức mã nguồn

| Thành phần | Nội dung |
| --- | --- |
| [Xử lý dữ liệu](src/movie_recommender/data/) | Chia tập, ánh xạ ID, dựng đồ thị thưa và lấy mẫu phim đối chứng. |
| [Mô hình](src/movie_recommender/models/) | Triển khai Most Popular, MF-BPR, EASE và LightGCN. |
| [Huấn luyện](src/movie_recommender/training/) | Tối ưu BPR, chọn checkpoint theo validation và lưu trạng thái để tiếp tục huấn luyện. |
| [Đánh giá](src/movie_recommender/evaluation/) | Lọc lịch sử, xếp hạng ứng viên, tính Recall, NDCG và độ phủ danh mục. |
| [Cấu hình](configs/) và [script thí nghiệm](scripts/) | Tham số mô hình, so sánh độ sâu LightGCN, đánh giá test và xuất biểu đồ. |
| [Kiểm thử](tests/) | Kiểm tra chỉ số xếp hạng, lấy mẫu, lan truyền gradient và khôi phục phiên huấn luyện. |

Dự án dùng Python, PyTorch, NumPy, SciPy, pandas và Matplotlib. Các phụ thuộc được khai báo trong [pyproject.toml](pyproject.toml).
