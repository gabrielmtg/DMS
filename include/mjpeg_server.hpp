#pragma once
#include <opencv2/opencv.hpp>
#include <atomic>
#include <mutex>
#include <thread>
#include <vector>
#include <cstring>
#include <unistd.h>
#include <sys/socket.h>
#include <netinet/in.h>

class MjpegServer {
private:
    int port_;
    int server_fd_ = -1;
    std::atomic<bool> running_{false};
    std::thread server_thread_;
    std::mutex frame_mutex_;
    std::vector<uchar> latest_jpeg_;

    void accept_loop() {
        while (running_) {
            sockaddr_in client_addr{};
            socklen_t len = sizeof(client_addr);
            int client_fd = accept(server_fd_, (sockaddr*)&client_addr, &len);
            if (client_fd < 0) continue;

            std::thread([this, client_fd]() {
                const char* header =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
                    "Cache-Control: no-cache\r\n\r\n";
                if (send(client_fd, header, std::strlen(header), MSG_NOSIGNAL) <= 0) {
                    close(client_fd);
                    return;
                }

                std::vector<uchar> buf;
                while (running_) {
                    {
                        std::lock_guard<std::mutex> lock(frame_mutex_);
                        buf = latest_jpeg_;
                    }
                    if (!buf.empty()) {
                        char part_hdr[128];
                        int n = std::snprintf(part_hdr, sizeof(part_hdr),
                            "--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %zu\r\n\r\n",
                            buf.size());
                        if (send(client_fd, part_hdr, n, MSG_NOSIGNAL) <= 0 ||
                            send(client_fd, buf.data(), buf.size(), MSG_NOSIGNAL) <= 0 ||
                            send(client_fd, "\r\n", 2, MSG_NOSIGNAL) <= 0) {
                            break;
                        }
                    }
                    std::this_thread::sleep_for(std::chrono::milliseconds(33));
                }
                close(client_fd);
            }).detach();
        }
    }

public:
    explicit MjpegServer(int port = 8080) : port_(port) {}

    ~MjpegServer() {
        running_ = false;
        if (server_fd_ >= 0) {
            shutdown(server_fd_, SHUT_RDWR);
            close(server_fd_);
        }
        if (server_thread_.joinable()) {
            server_thread_.join();
        }
    }

    bool start() {
        server_fd_ = socket(AF_INET, SOCK_STREAM, 0);
        if (server_fd_ < 0) return false;

        int opt = 1;
        setsockopt(server_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));

        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_addr.s_addr = INADDR_ANY;
        addr.sin_port = htons(port_);

        if (bind(server_fd_, (sockaddr*)&addr, sizeof(addr)) < 0 || listen(server_fd_, 4) < 0) {
            close(server_fd_);
            server_fd_ = -1;
            return false;
        }

        running_ = true;
        server_thread_ = std::thread(&MjpegServer::accept_loop, this);
        return true;
    }

    void publish(const cv::Mat& bgr_frame) {
        if (!running_ || bgr_frame.empty()) return;
        std::vector<uchar> encoded;
        std::vector<int> params = {cv::IMWRITE_JPEG_QUALITY, 75};
        cv::imencode(".jpg", bgr_frame, encoded, params);

        std::lock_guard<std::mutex> lock(frame_mutex_);
        latest_jpeg_ = std::move(encoded);
    }
};
