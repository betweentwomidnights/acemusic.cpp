#pragma once
#include <atomic>
#include <chrono>
#include <filesystem>
#include <thread>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <cerrno>
#include <spawn.h>
#include <signal.h>
#include <sys/wait.h>
extern char **environ;
#endif

namespace acemusic {
inline void run_process(std::vector<std::string> args, const std::atomic<bool>* cancel = nullptr) {
#ifdef _WIN32
    // Quote argv using the Windows CRT backslash rules. No shell is involved.
    std::wstring command;
    for (const auto& arg : args) {
        if (!command.empty()) command += L' ';
        command += L'"';
        size_t slashes = 0;
        for (wchar_t c : std::filesystem::u8path(arg).wstring()) {
            if (c == L'\\') {
                ++slashes;
                continue;
            }
            command.append(c == L'"' ? 2 * slashes + 1 : slashes, L'\\');
            slashes = 0;
            command += c;
        }
        command.append(2 * slashes, L'\\');
        command += L'"';
    }
    STARTUPINFOW startup{};
    startup.cb = sizeof(startup);
    PROCESS_INFORMATION child{};
    HANDLE group = cancel ? CreateJobObjectW(nullptr, nullptr) : nullptr;
    if (cancel && !group) throw std::runtime_error("cannot create job for " + args.front());
    if (!CreateProcessW(nullptr, command.data(), nullptr, nullptr, TRUE, cancel ? CREATE_SUSPENDED : 0,
                        nullptr, nullptr, &startup, &child)) {
        if (group) CloseHandle(group);
        throw std::runtime_error("cannot start " + args.front() + ": " + std::to_string(GetLastError()));
    }
    if (group && (!AssignProcessToJobObject(group, child.hProcess) || ResumeThread(child.hThread) == DWORD(-1))) {
        TerminateProcess(child.hProcess, 1);
        CloseHandle(child.hThread);
        CloseHandle(child.hProcess);
        CloseHandle(group);
        throw std::runtime_error("cannot start cancellable process: " + args.front());
    }
    CloseHandle(child.hThread);
    DWORD waited;
    do {
        if (cancel && cancel->load()) TerminateJobObject(group, 1);
        waited = WaitForSingleObject(child.hProcess, cancel ? 100 : INFINITE);
    } while (waited == WAIT_TIMEOUT);
    DWORD exit_code = 1;
    if (waited == WAIT_OBJECT_0) GetExitCodeProcess(child.hProcess, &exit_code);
    CloseHandle(child.hProcess);
    if (group) CloseHandle(group);
    const bool success = exit_code == 0;
#else
    std::vector<char*> argv;
    for (auto& arg : args) argv.push_back(arg.data());
    argv.push_back(nullptr);
    pid_t pid;
    posix_spawnattr_t attr;
    if (cancel) {
        const int init = posix_spawnattr_init(&attr);
        if (init) throw std::runtime_error("cannot initialize process attributes");
        const int flags = posix_spawnattr_setflags(&attr, POSIX_SPAWN_SETPGROUP);
        const int group = posix_spawnattr_setpgroup(&attr, 0);
        if (flags || group) {
            posix_spawnattr_destroy(&attr);
            throw std::runtime_error("cannot initialize process group");
        }
    }
    const int error = posix_spawnp(&pid, argv.front(), nullptr, cancel ? &attr : nullptr, argv.data(), environ);
    if (cancel) posix_spawnattr_destroy(&attr);
    if (error) throw std::runtime_error("cannot start " + args.front() + ": " + std::to_string(error));
    int status = 0;
    pid_t waited;
    do {
        if (cancel && cancel->load()) kill(-pid, SIGKILL);
        waited = waitpid(pid, &status, cancel ? WNOHANG : 0);
        if (waited == 0) std::this_thread::sleep_for(std::chrono::milliseconds(100));
    } while (waited == 0 || (waited < 0 && errno == EINTR));
    const bool success = waited == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0;
#endif
    if (!success) throw std::runtime_error(args.front() + " failed");
}

}
