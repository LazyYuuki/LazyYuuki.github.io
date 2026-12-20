---
title: Lập luận ủng hộ Zig
description: "Những điểm khiến tôi thấy Zig thú vị: cấp phát bộ nhớ tường minh, kiểm tra an toàn và generic không cần cú pháp riêng."
published: 2026-12-20
category: Engineering
tags:
  - zig
lang: vi
translationKey: the-case-for-zig
---

Điều thu hút tôi ở Zig không phải là nó giúp tôi khỏi phải làm việc ở mức thấp. Điều tôi thích là khi đọc mã, tôi có thể thấy những quyết định về bộ nhớ, kiểm tra an toàn và thời điểm thực thi.

**Bạn chọn cách cấp phát bộ nhớ.** Zig không cần bộ thu gom rác, và hàm nào cần cấp phát có thể nhận allocator từ bên gọi. Chẳng hạn, bên gọi có thể truyền một arena vào bộ phân tích cú pháp để giải phóng toàn bộ bộ nhớ cùng lúc, mà bộ phân tích không phải tự chọn cách quản lý đó. Đổi lại, bạn vẫn phải biết ai sở hữu vùng nhớ và cần giữ nó trong bao lâu.

**Kiểm tra an toàn bắt được một số lỗi, chứ không phải tất cả.** Nếu Zig biết ngay lúc biên dịch rằng một chỉ số vượt giới hạn, nó có thể từ chối biên dịch. Nếu chỉ số chỉ được xác định lúc chạy, các bản dựng bật kiểm tra an toàn sẽ kiểm tra nó khi chương trình chạy. Điều đó hữu ích, nhưng không loại bỏ mọi hành vi không xác định hay những lỗi như dùng vùng nhớ đã giải phóng.

**`comptime` cho phép viết generic mà không cần cú pháp riêng.** Một hàm có thể nhận một kiểu lúc biên dịch và trả về một struct dành riêng cho kiểu đó. Struct có thể định nghĩa phương thức bên cạnh các trường dữ liệu, nên bạn có thể tạo giao diện hữu ích cho kiểu của mình mà không cần đến class.

Với tôi, đây là sự đánh đổi đáng giá khi muốn kiểm soát chi phí của một lớp trừu tượng và sẵn sàng tự chịu trách nhiệm về các chi tiết. [Tài liệu ngôn ngữ Zig](https://ziglang.org/documentation/master/) giải thích kỹ hơn về từng lựa chọn này.
