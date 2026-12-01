# PHẢN BIỆN TIỂU LUẬN CHUYÊN NGÀNH

**Đề tài:** Tìm hiểu mô hình DeepVARX và ứng dụng vào bài toán dự báo giá thu mua cà phê ở Việt Nam.

Đánh giá bản `Report_TLCN_v2(2).docx` gồm 144 trang dưới góc độ của một giảng viên phản biện có kinh nghiệm về nghiên cứu khoa học, học máy, kinh tế lượng và dự báo chuỗi thời gian.

Tiêu chuẩn đánh giá không chỉ dừng ở việc báo cáo trình bày đầy đủ lý thuyết, xây dựng được mô hình hay có sản phẩm phần mềm, mà quan trọng hơn là:

- Tính đúng đắn về mặt lý thuyết và toán học.
- Tính logic và nhất quán giữa các chương.
- Tính khoa học của phương pháp nghiên cứu.
- Độ tin cậy và công bằng của thực nghiệm.
- Khả năng chứng minh các nhận định và kết luận.
- Tính đóng góp, khả năng tái lập và giá trị ứng dụng.
- Những vấn đề có thể bị hội đồng chất vấn khi bảo vệ.

Phân biệt giữa lỗi khoa học nghiêm trọng, hạn chế nghiên cứu có thể chấp nhận ở cấp độ tiểu luận chuyên ngành và lỗi trình bày thông thường. Không nhất thiết mọi hạn chế đều phải được giải quyết bằng cách mở rộng đề tài.

# I. Đánh giá tổng quan

## 1. Nhận định chung của giảng viên phản biện

Đề tài có khối lượng thực hiện tương đối lớn so với yêu cầu của một tiểu luận chuyên ngành Công nghệ thông tin. Nhóm không chỉ dừng lại ở việc áp dụng LSTM để dự báo giá cà phê mà đã xây dựng một quy trình nghiên cứu kết hợp nhiều phương pháp:

- Kinh tế lượng chuỗi thời gian: ADF, KPSS, Johansen, Granger, VAR, VARX.
- Khám phá dữ liệu: CCF, VIF, BDS, Variance Ratio, XGBoost.
- Học sâu: LSTM, DeepVAR, DeepVARX.
- Đánh giá thực nghiệm: RMSE, MAE, MAPE, DA, Diebold–Mariano, Clark–West.
- Thí nghiệm đối chứng loại bỏ biến ngoại sinh và kiểm tra nhiều hạt giống ngẫu nhiên.
- Xây dựng hệ thống phần mềm bằng Streamlit.

Điểm đáng ghi nhận là nhóm đã cố gắng xây dựng cơ sở khoa học cho việc lựa chọn mô hình và đặc trưng, thay vì chỉ huấn luyện nhiều mô hình rồi chọn mô hình có sai số thấp nhất.

Tuy nhiên, **vấn đề lớn nhất của báo cáo hiện tại không nằm ở khối lượng công việc mà nằm ở độ chặt chẽ của phương pháp thực nghiệm và mức độ thuyết phục của các kết luận khoa học.**

Một số kết luận đang được phát biểu mạnh hơn mức mà kết quả thực nghiệm có thể chứng minh. Ngoài ra, có những điểm chưa thống nhất giữa quy trình được mô tả trong Chương 4 và kết quả thực tế tại Chương 5.

Đặc biệt, có một số vấn đề liên quan đến dữ liệu nội suy, quy tắc lựa chọn biến ngoại sinh, định danh mô hình DeepVARX và kiểm định thống kê gộp bốn tỉnh. Đây là những vấn đề cần được ưu tiên trước khi chỉnh sửa câu chữ.

## 2. Chấm điểm sơ bộ

Đây là thang điểm phản biện do tôi xây dựng, không phải thang điểm chính thức của khoa. Điểm được đánh giá dựa trên nội dung báo cáo, chưa bao gồm kiểm tra mã nguồn, chạy lại thực nghiệm và phần bảo vệ trực tiếp.

**Điểm đánh giá bản hiện tại: 7,7/10 — Khá, tiệm cận mức Giỏi.**

| Tiêu chí | Điểm /10 |
|---|---:|
| Tính cấp thiết và ý nghĩa đề tài | 9,0 |
| Khối lượng công việc | 9,5 |
| Cơ sở lý thuyết | 8,2 |
| Tổng quan nghiên cứu | 7,5 |
| Dữ liệu và tiền xử lý | 6,5 |
| Phương pháp thực nghiệm | 7,3 |
| Đánh giá và kiểm định thống kê | 7,0 |
| Tính đóng góp khoa học | 7,5 |
| Triển khai ứng dụng | 8,5 |
| Hình thức và tính hoàn thiện | 6,0 |

Nếu nhóm giải quyết được các vấn đề cốt lõi về dữ liệu, kiểm định thống kê và hoàn thiện báo cáo, đề tài có tiềm năng đạt khoảng **8,5–9,0 điểm** ở cấp độ tiểu luận chuyên ngành.

# II. Tổng hợp những vấn đề cần sửa quan trọng nhất

| STT | Vấn đề | Mức độ |
|---|---|---|
| 1 | Có 1.423/3.609 ngày mang cờ nội suy giá nội địa | Nghiêm trọng |
| 2 | Chưa chứng minh đầy đủ tính sẵn có của dữ liệu ngoại sinh tại thời điểm dự báo | Nghiêm trọng |
| 3 | Kiểm định DM gộp 4.332 quan sát có nguy cơ bỏ qua phụ thuộc liên tỉnh | Nghiêm trọng |
| 4 | Hai biến ngoại sinh được chọn dù không đạt quy tắc sàng lọc đã thiết lập | Nghiêm trọng |
| 5 | Chưa phân biệt rõ DeepVARX tham chiếu và kiến trúc do nhóm xây dựng | Quan trọng |
| 6 | Tính hợp lệ của Clark–West đối với các mô hình học sâu | Quan trọng |
| 7 | Chuẩn hóa dữ liệu có sử dụng thông tin Validation | Quan trọng |
| 8 | Chưa tách riêng đóng góp của từng cơ chế Attention | Quan trọng |
| 9 | Tên VAR, VARX chưa phản ánh chính xác mô hình VECM, VECM-X được thực nghiệm | Quan trọng |
| 10 | Kết luận vượt quá phạm vi bằng chứng thực nghiệm | Quan trọng |
| 11 | Chưa đánh giá chất lượng dự báo xác suất của DeepVAR | Trung bình |
| 12 | Thiếu tóm tắt, mục lục và nhiều hình ảnh kết quả | Cần hoàn thiện |

Không phải tất cả các vấn đề trên đều đòi hỏi huấn luyện lại mô hình. Một số có thể giải quyết bằng việc điều chỉnh cách diễn giải, nhưng những vấn đề liên quan đến nguồn dữ liệu và tính hợp lệ của thực nghiệm cần được kiểm tra thực tế.

# III. Phản biện phần mở đầu

**Đánh giá: 8,0/10 — Khá tốt.**

## 1. Tên đề tài

Tên hiện tại:

> Tìm hiểu mô hình DeepVARX và ứng dụng vào bài toán dự báo giá thu mua cà phê ở Việt Nam.

Tên đề tài phù hợp với cấp độ tiểu luận chuyên ngành, thể hiện được đối tượng nghiên cứu và bài toán ứng dụng.

Tuy nhiên, có hai điểm cần cân nhắc.

Thứ nhất, cụm từ “giá thu mua cà phê ở Việt Nam” có phạm vi khá rộng, trong khi dữ liệu thực tế chỉ tập trung vào cà phê Robusta tại bốn khu vực Tây Nguyên.

Thứ hai, cụm từ “Tìm hiểu mô hình DeepVARX” tạo cảm giác DeepVARX là một kiến trúc đã được công bố và nhóm chỉ nghiên cứu, cài đặt lại. Trong khi nội dung báo cáo thể hiện nhóm đang xây dựng một kiến trúc kết hợp nhiều thành phần.

Nếu được phép điều chỉnh tên đề tài, tôi đề xuất:

**Nghiên cứu mô hình DeepVARX và ứng dụng dự báo giá thu mua cà phê Robusta tại Tây Nguyên.**

Hoặc nếu muốn nhấn mạnh phần kiến trúc do nhóm xây dựng:

**Xây dựng mô hình DeepVARX kết hợp cơ chế chú ý cho bài toán dự báo giá thu mua cà phê Robusta tại Tây Nguyên.**

Nếu tên đề tài đã được đăng ký chính thức thì không nhất thiết phải thay đổi. Nhóm chỉ cần làm rõ phạm vi nghiên cứu và cách định nghĩa DeepVARX trong báo cáo.

## 2. Tính cấp thiết của đề tài

### Ưu điểm

Phần này được triển khai tương đối logic, đi từ vai trò kinh tế của cà phê Việt Nam, đặc điểm biến động giá, nhu cầu dự báo ngắn hạn đến hạn chế của các mô hình tuyến tính và tiềm năng của học sâu.

Đặc biệt, nhận định tại phần mở đầu rằng không thể mặc định học sâu luôn vượt trội hơn mô hình kinh tế lượng cổ điển là một quan điểm khoa học đúng đắn. (Báo cáo, trang 14.)

### Hạn chế

Nhóm đang đề cập đến khả năng hỗ trợ người nông dân và doanh nghiệp ra quyết định giao dịch, nhưng chưa xác định cụ thể:

- Thời điểm hệ thống phát hành dự báo.
- Thời điểm giá thực tế được công bố.
- Khoảng thời gian mà người sử dụng có thể hành động dựa trên dự báo.
- Mức sai số nào được xem là có giá trị thực tiễn.

Ví dụ, sai số trung bình khoảng 797 VNĐ/kg có thể tốt về mặt thống kê, nhưng chưa đủ để kết luận rằng người sử dụng có thể giao dịch hiệu quả hơn.

Đề tài không nghiên cứu chiến lược giao dịch, chi phí giao dịch hoặc hiệu quả kinh tế nên chỉ nên khẳng định hệ thống cung cấp **thông tin tham khảo hỗ trợ theo dõi biến động giá**.

## 3. Mục tiêu nghiên cứu

Mục tiêu hiện tại khá đầy đủ nhưng chưa được cụ thể hóa thành các câu hỏi nghiên cứu có thể kiểm chứng.

Tôi đề xuất bổ sung một nhóm câu hỏi nghiên cứu ngay sau phần mục tiêu:

| Câu hỏi | Nội dung cần kiểm chứng |
|---|---|
| RQ1 | Các chuỗi giá cà phê tại bốn địa phương có mối liên hệ ngắn hạn và dài hạn như thế nào? |
| RQ2 | Việc bổ sung biến ngoại sinh có giúp cải thiện độ chính xác dự báo không? |
| RQ3 | DeepVARX có đạt hiệu quả dự báo ngoài mẫu tốt hơn các mô hình đối chuẩn không? |
| RQ4 | Kiến trúc chú ý kết hợp học phần dư có mang lại lợi ích so với LSTM thông thường không? |
| RQ5 | Kết quả dự báo có ổn định qua các lần khởi tạo ngẫu nhiên không? |

Việc bổ sung các câu hỏi này giúp kết nối toàn bộ báo cáo:

```mermaid
flowchart TD
 A[Phần mở đầu: Xác định câu hỏi nghiên cứu] --> B[Chương 1–2: Xây dựng cơ sở lý thuyết]
 B --> C[Chương 3–4: Thiết kế dữ liệu và phương pháp kiểm chứng]
 C --> D[Chương 5: Trả lời từng câu hỏi bằng thực nghiệm]
 D --> E[Kết luận: Tổng hợp phát hiện và giới hạn nghiên cứu]
```

## 4. Tổng quan các công trình nghiên cứu liên quan

Phần tổng quan đã có bảng đối chiếu công trình, dữ liệu, phương pháp, đóng góp, hạn chế và nội dung kế thừa. Đây là cách trình bày tốt hơn việc chỉ liệt kê các bài báo. (Báo cáo, trang 17.)

Tuy nhiên, nhóm cần cải thiện ba vấn đề.

**Một là, thiếu nghiên cứu trực tiếp về kiến trúc trọng tâm DeepVARX.**

Báo cáo dẫn Salinas, Rangapuram và Bahdanau để giải thích các thành phần riêng lẻ, nhưng cần chỉ rõ tài liệu nào là nguồn trực tiếp của DeepVARX và thành phần nào do nhóm tự thiết kế.

**Hai là, khoảng trống nghiên cứu chưa đủ thuyết phục.**

Việc các công trình trước chưa sử dụng dữ liệu bốn tỉnh Tây Nguyên không tự động tạo ra một đóng góp mới về thuật toán. Đây chủ yếu là khoảng trống về phạm vi ứng dụng và thực nghiệm.

**Ba là, chưa đối chiếu với những kiến trúc học sâu đa biến có cơ chế chọn lọc đặc trưng.**

Chẳng hạn, Temporal Fusion Transformer cũng sử dụng cơ chế lựa chọn biến, xử lý thông tin theo thời gian và dự báo chuỗi. Nhóm có thể bổ sung vào tổng quan để xác định điểm khác biệt của kiến trúc mình xây dựng mà không nhất thiết phải triển khai thêm mô hình.

## 5. Kết quả dự kiến đạt được

Tại mục 7, báo cáo sử dụng cụm từ:

> “qua đó làm rõ ưu thế về độ chính xác của DeepVARX.”

Cách viết này mang tính định trước kết quả. (Báo cáo, trang 19.)

Một nghiên cứu khách quan phải chấp nhận cả khả năng mô hình đề xuất không vượt trội.

Nên sửa thành:

> Xây dựng, huấn luyện và đánh giá mô hình DeepVARX cùng các mô hình đối chuẩn trên bộ dữ liệu thực tế tại bốn địa phương Tây Nguyên, qua đó xác định hiệu quả dự báo, ưu điểm và hạn chế của DeepVARX trong phạm vi nghiên cứu.

# IV. Phản biện Chương 1 – Tổng quan về chuỗi thời gian

**Đánh giá: 8,2/10 — Tốt.**

## 1. Nhận xét tổng thể

Chương 1 có nền tảng lý thuyết tương đối tốt, bao quát các kiến thức cần thiết để triển khai đề tài. Các nội dung không chỉ mang tính giáo trình mà đã có sự liên hệ với những kiểm định thực tế ở Chương 4 và Chương 5.

Tuy nhiên, cần phân biệt rõ kiểm định thống kê cung cấp bằng chứng gì và không cung cấp bằng chứng gì. Đây là vấn đề quan trọng xuyên suốt báo cáo.

## 2. Mục 1.1 – Khái niệm và đặc trưng của chuỗi thời gian

Nội dung cơ bản chính xác, trình bày được chuỗi đơn biến, đa biến, xu hướng, chu kỳ và mùa vụ.

Hình 1.3 minh họa nhiệt độ, độ ẩm và áp suất trên cùng một trục tung. Do áp suất có giá trị khoảng 1.000 hPa, hai chuỗi còn lại bị nén xuống phía dưới, khiến hình khó thể hiện sự biến động. (Báo cáo, trang 24.)

Nên sử dụng các biểu đồ con chung trục thời gian hoặc chuẩn hóa các chuỗi trước khi minh họa.

Ngoài ra, nên bổ sung nguồn cho Hình 1.1–1.5. Nếu hình do nhóm tự tạo thì ghi rõ “Nguồn: Nhóm tác giả minh họa”.

## 3. Mục 1.2 – Tính dừng, ADF và KPSS

Đây là phần được viết khá tốt. Nhóm đã nhận thức được rằng không bác bỏ giả thuyết không không đồng nghĩa với việc chứng minh giả thuyết đó đúng.

Tuy nhiên, cách diễn giải kết quả kết hợp ADF và KPSS cần chính xác hơn.

| ADF | KPSS | Diễn giải |
|---|---|---|
| Bác bỏ H₀ | Không bác bỏ H₀ | Bằng chứng ủng hộ tính dừng |
| Không bác bỏ H₀ | Bác bỏ H₀ | Bằng chứng ủng hộ tính không dừng |
| Bác bỏ H₀ | Bác bỏ H₀ | Kết quả chưa nhất quán |
| Không bác bỏ H₀ | Không bác bỏ H₀ | Chưa đủ bằng chứng để kết luận rõ ràng |

Không thể chỉ dựa vào kết quả kiểm định ở mức gốc để khẳng định chuỗi là I(1). Cần kiểm tra thêm tính dừng sau sai phân bậc nhất.

Ngoài ra, phải làm rõ việc sử dụng thành phần hằng số và xu thế trong hai kiểm định, vì kết quả có thể thay đổi theo cấu hình.

## 4. Mục 1.3 – Đồng liên kết

Việc đưa đồng liên kết Johansen vào nghiên cứu là hợp lý vì bốn chuỗi giá cà phê có mức độ liên thông cao.

Điểm mạnh là nhóm không áp dụng sai phân một cách máy móc rồi bỏ qua quan hệ cân bằng dài hạn.

Tuy nhiên, cần nhấn mạnh rằng:

- Đồng liên kết không chứng minh các chuỗi có quan hệ nhân quả kinh tế.
- Đồng liên kết không bảo đảm VECM sẽ có sai số dự báo thấp hơn mọi mô hình khác.
- Hạng đồng liên kết phụ thuộc vào cấu hình kiểm định, bậc trễ và thành phần tất định.

Kết quả đồng liên kết là cơ sở lựa chọn cấu trúc mô hình, không phải bằng chứng trực tiếp về hiệu quả dự báo.

## 5. Kiểm định Granger và tương quan chéo CCF

Nhóm sử dụng Granger kết hợp sai số chuẩn vững White HC1 là một điểm đáng ghi nhận.

Tuy nhiên, White HC1 chủ yếu điều chỉnh ảnh hưởng của phương sai sai số thay đổi, không tự động giải quyết hiện tượng tự tương quan phần dư.

Nếu phần dư của phương trình kiểm định còn tự tương quan, nhóm cần xem xét đặc tả độ trễ hoặc sử dụng ước lượng hiệp phương sai phù hợp như HAC.

Đồng thời, nên thống nhất cách sử dụng thuật ngữ:

| Cách diễn đạt nên tránh | Cách diễn đạt phù hợp |
|---|---|
| X gây ra biến động Y | X có thông tin hỗ trợ dự báo Y |
| Granger chứng minh quan hệ nhân quả | Granger cung cấp bằng chứng về khả năng dự báo theo độ trễ |
| Biến X tác động trực tiếp đến giá | Biến X có mối liên hệ với biến động giá |
| CCF xác định nguyên nhân | CCF khảo sát mối liên hệ theo độ trễ |

## 6. Kiểm định BDS và bước ngẫu nhiên

Đây là một nội dung có nguy cơ bị diễn giải quá mức.

BDS kiểm tra giả thuyết các quan sát độc lập và cùng phân phối. Khi áp dụng trên phần dư của mô hình tuyến tính, việc bác bỏ giả thuyết i.i.d. cho thấy phần dư có cấu trúc phụ thuộc chưa được giải thích đầy đủ.

Tuy nhiên, nguyên nhân có thể là quan hệ phi tuyến, tự tương quan còn sót lại, phương sai thay đổi theo thời gian hoặc đặc tả mô hình chưa phù hợp.

Do đó:

**BDS bác bỏ i.i.d. không đồng nghĩa với việc chứng minh dữ liệu chắc chắn có quan hệ phi tuyến mà LSTM có thể khai thác hiệu quả.**

Tương tự, việc bác bỏ giả thuyết bước ngẫu nhiên không chứng minh rằng mô hình học sâu sẽ dự báo tốt hơn Naive.

Nhóm nên sử dụng các kiểm định này như cơ sở để xem xét và thử nghiệm mô hình phi tuyến, thay vì xem chúng là bằng chứng khẳng định ưu thế của học sâu.

# V. Phản biện Chương 2 – Các mô hình dự báo

**Đánh giá: 8,0/10 — Tốt, cần làm rõ định danh.**

Đây là chương quan trọng nhất về cơ sở thuật toán, đặc biệt vì tên đề tài tập trung vào DeepVARX.

## 1. Mục 2.1 – Mô hình VAR

Việc trình bày VAR làm nền tảng cho VARX và các mô hình học sâu là hợp lý.

Vấn đề cần chú ý là kết quả Johansen ở Chương 5 xác định hạng đồng liên kết bằng 3. Theo báo cáo, nhóm bổ sung ba thành phần hiệu chỉnh sai số ECT vào các mô hình tuyến tính.

Như vậy, mô hình thực nghiệm không còn là VAR sai phân thông thường mà mang cấu trúc VECM.

Nhóm nên phân biệt:

$$
\text{VAR}(p):\quad Y_t=c+\sum_{i=1}^{p}A_iY_{t-i}+\varepsilon_t
$$

và:

$$
\Delta Y_t=c+\alpha\beta^\top Y_{t-1}+\sum_{i=1}^{p-1}\Gamma_i\Delta Y_{t-i}+\varepsilon_t
$$

Trong đó, thành phần $\alpha\beta^\top Y_{t-1}$ biểu diễn cơ chế hiệu chỉnh sai số.

Nếu nhóm vẫn sử dụng tên VAR trong giao diện phần mềm, cần chú thích rõ:

> VAR là tên nhóm mô hình. Trong thực nghiệm chính thức, mô hình được triển khai dưới dạng VECM do các chuỗi nội sinh tồn tại đồng liên kết.

## 2. Mục 2.2 – Mô hình VARX

Tương tự VAR, mô hình có bổ sung ECT và biến ngoại sinh nên được định danh rõ là VECM-X.

Một vấn đề khác là thuật ngữ “ngoại sinh”.

Giá London, Arabica, Brent và tỷ giá được sử dụng làm biến giải thích bên ngoài hệ bốn chuỗi giá nội địa. Tuy nhiên, điều đó không đồng nghĩa với việc nhóm đã chứng minh tính ngoại sinh nghiêm ngặt theo nghĩa kinh tế lượng.

Nên giải thích:

> Trong phạm vi nghiên cứu, biến ngoại sinh được hiểu là các biến đầu vào bên ngoài hệ thống bốn chuỗi giá nội sinh, được sử dụng để bổ sung thông tin dự báo.

Cách định nghĩa này phù hợp hơn với mục tiêu dự báo của đề tài.

## 3. Mục 2.3 – Mô hình LSTM

Phần lý thuyết LSTM nhìn chung phù hợp với vai trò mô hình đối chuẩn.

Điều cần nhấn mạnh là LSTM trong thực nghiệm không phải LSTM đơn biến cơ bản. Mô hình sử dụng bốn chuỗi nội sinh và sáu biến ngoại sinh, đồng thời dự báo bốn giá đầu ra.

Do đó, khi so sánh với DeepVARX, hai mô hình có cùng tập thông tin đầu vào.

Đây là một thiết kế đối chứng tốt, giúp giảm ảnh hưởng của sự khác biệt về dữ liệu đầu vào khi đánh giá kiến trúc.

Tuy nhiên, cần trình bày rõ LSTM có sử dụng kết nối học phần dư hay không trong từng thí nghiệm. Nếu LSTM và DeepVARX khác nhau đồng thời ở Attention, Residual Learning và số tham số, không thể quy toàn bộ chênh lệch hiệu suất cho Attention.

## 4. Mục 2.4 – Mô hình DeepVAR

### Ưu điểm

Nhóm đã xây dựng DeepVAR theo hướng dự báo phân phối xác suất đa biến, sử dụng LSTM, vector kỳ vọng, ma trận hiệp phương sai hạng thấp và Gaussian Negative Log-Likelihood.

Đây là hướng tiếp cận phù hợp với các tài liệu tham chiếu được nêu trong báo cáo.

Cấu trúc hiệp phương sai:

$$
\Sigma_t=D_t+V_tV_t^\top
$$

cho phép biểu diễn sự phụ thuộc giữa các chuỗi đầu ra và bảo đảm ma trận hiệp phương sai xác định dương nếu các phần tử đường chéo của $D_t$ dương.

### Vấn đề 1: Không nên gọi là DeepVAR nguyên bản một cách tuyệt đối

Tài liệu [6] có tên *High-Dimensional Multivariate Forecasting with Low-Rank Gaussian Copula Processes*. Trong khi phiên bản được triển khai trong báo cáo sử dụng sai phân chuẩn hóa và đầu ra Gaussian đa biến.

Nhóm cần phân biệt giữa việc kế thừa kiến trúc và tái lập đầy đủ phương pháp của bài báo gốc, đặc biệt là các phép biến đổi biên và cấu trúc Copula.

Nên gọi:

> Phiên bản DeepVAR sử dụng phân phối chuẩn đa biến, được triển khai dựa trên hướng tiếp cận của Salinas và cộng sự.

Không nên gọi là “DeepVAR chuẩn công bố” nếu chưa chứng minh được sự tương đương đầy đủ.

### Vấn đề 2: Chưa khai thác đặc trưng dự báo xác suất

DeepVAR tạo ra cả kỳ vọng và hiệp phương sai nhưng báo cáo chủ yếu sử dụng kỳ vọng để tính RMSE, MAE và MAPE.

Như vậy, phần đánh giá mới phản ánh chất lượng dự báo điểm, chưa đánh giá được ưu điểm chính của kiến trúc xác suất.

Nếu có điều kiện, nhóm có thể bổ sung khoảng dự báo 90% hoặc 95%, tỷ lệ bao phủ thực tế và độ rộng khoảng dự báo.

Nếu không mở rộng thực nghiệm, chỉ cần ghi nhận đây là giới hạn nghiên cứu.

### Vấn đề 3: Hiệu quả của cấu trúc hạng thấp với bốn biến

Với bốn biến đầu ra và rank = 2:

- Ma trận hiệp phương sai đầy đủ đối xứng có 10 phần tử độc lập.
- Cấu trúc hạng thấp cộng đường chéo sử dụng 4 tham số đường chéo và 8 phần tử của ma trận nhân tố.

Trong trường hợp cụ thể này, không thể khẳng định cấu trúc hạng thấp làm giảm số lượng đầu ra tham số so với mọi cách tham số hóa hiệp phương sai đầy đủ.

Ưu điểm tiết kiệm tham số chủ yếu rõ rệt khi số chiều lớn và hạng được giữ nhỏ.

## 5. Mục 2.5 – Mô hình DeepVARX

### 5.1. Vấn đề định danh kiến trúc

Đây là vấn đề tôi đặc biệt quan tâm khi phản biện.

DeepVAR trong báo cáo sử dụng Gaussian NLL và đầu ra phân phối xác suất. Trong khi DeepVARX sử dụng:

- Variable Attention.
- LSTM.
- Temporal Attention.
- Residual Learning.
- Đầu ra dự báo điểm.
- Hàm mất mát MSE hoặc Smooth L1 trong các cấu hình khảo sát.

Hai mô hình khác nhau không chỉ ở việc có hay không có biến ngoại sinh.

```mermaid
flowchart TD
 subgraph A[DeepVAR]
 A1[4 biến nội sinh] --> A2[Sai phân và chuẩn hóa] --> A3[Global LSTM] --> A4[Kỳ vọng và hiệp phương sai] --> A5[Gaussian NLL]
 end
 subgraph B[DeepVARX]
 B1[4 nội sinh + 6 ngoại sinh] --> B2[Variable Attention] --> B3[LSTM] --> B4[Temporal Attention] --> B5[Residual Learning + MSE]
 end
```

*Sơ đồ khái quát sự khác biệt giữa hai kiến trúc được triển khai trong báo cáo: DeepVAR dự báo phân phối, DeepVARX dự báo điểm.*

Một giảng viên có thể hỏi:

> Tại sao mô hình DeepVARX của nhóm không còn đầu ra phân phối xác suất như DeepVAR? Nếu bỏ thành phần xác suất và thay bằng Attention kết hợp LSTM thì cơ sở nào để gọi đây là DeepVARX?

Nhóm cần chuẩn bị câu trả lời rõ ràng.

Tôi đề xuất bổ sung ngay đầu Mục 2.5:

> Trong phạm vi đề tài, DeepVARX được xây dựng theo hướng mô hình tự hồi quy vector phi tuyến có tích hợp biến ngoại sinh. Kiến trúc sử dụng mạng LSTM kết hợp cơ chế chú ý theo biến, chú ý theo thời gian và học phần dư để dự báo đồng thời nhiều chuỗi giá. Khác với phiên bản DeepVAR sử dụng đầu ra phân phối xác suất, DeepVARX trong nghiên cứu tập trung vào dự báo điểm.

Cách viết này giúp bảo vệ định danh mô hình mà không cần tuyên bố đây là một kiến trúc chuẩn đã được công bố.

### 5.2. Variable Attention không đồng nghĩa với mức độ ảnh hưởng kinh tế

Trọng số Attention có thể được sử dụng để quan sát mức độ ưu tiên tương đối của mô hình đối với các đặc trưng.

Tuy nhiên, không nên kết luận biến có trọng số Attention cao nhất là biến tác động mạnh nhất đến giá cà phê.

Trọng số còn phụ thuộc vào chuẩn hóa dữ liệu, tương quan giữa các đặc trưng, tham số mạng và các tầng xử lý phía sau.

Nếu muốn đánh giá đóng góp của biến, thí nghiệm loại bỏ biến hoặc permutation importance theo cấu trúc thời gian sẽ cung cấp bằng chứng bổ sung phù hợp hơn.

### 5.3. Residual Learning là lựa chọn phù hợp

Đây là một trong những điểm thiết kế hợp lý nhất của mô hình.

Thay vì dự báo trực tiếp giá ở thời điểm tiếp theo, mô hình học mức thay đổi so với giá gần nhất:

$$
\widehat Y_{t+1}=Y_t+f_\theta(Y_{t-L+1:t},X_{t-L+1:t})
$$

Với chuỗi giá có tính duy trì cao, cách thiết kế này giúp mô hình có điểm xuất phát là dự báo Naive và tập trung học phần biến động.

Tuy nhiên, để chứng minh hiệu quả riêng của Residual Learning, cần có một phiên bản cùng kiến trúc nhưng không sử dụng kết nối phần dư.

### 5.4. Hàm mất mát định hướng

Báo cáo dành nội dung lý thuyết cho hàm mất mát kết hợp thành phần phạt hướng.

Nhưng kết quả tối ưu ở Chương 5 cho thấy trọng số phạt hướng được chọn bằng 0 đối với cả LSTM và DeepVARX.

Như vậy, mô hình DeepVARX cuối cùng thực chất được huấn luyện bằng MSE thuần túy.

Điều này không phải thất bại nghiên cứu. Ngược lại, đây là một kết quả thực nghiệm có giá trị: thành phần phạt hướng chưa cho thấy lợi ích theo tiêu chí lựa chọn RMSE Validation.

Nhóm không nên liệt kê hàm mất mát định hướng như một thành phần đã góp phần tạo ra hiệu suất cuối cùng.

---

*Ghi chú: Tệp chuyển nội dung phản biện đã hiển thị trong cuộc trò chuyện sang Markdown, đến hết mục V.5.4; không bổ sung phản biện mới. Các nhận định thực nghiệm chưa được kiểm chứng lại khi xuất tệp.*
