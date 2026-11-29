/* Mirror bundled sqlite3.c large-file and platform feature macros before any
 * system headers so `int (*)(int, struct stat *)` matches SQLite's osFstat. */
#ifndef SQLITE_DISABLE_LFS
# define _LARGE_FILE 1
# ifndef _FILE_OFFSET_BITS
#  define _FILE_OFFSET_BITS 64
# endif
# define _LARGEFILE_SOURCE 1
#endif

#if defined(__GNUC__) && !defined(_GNU_SOURCE)
# define _GNU_SOURCE
#endif

#if defined(__OpenBSD__) && !defined(_BSD_SOURCE)
# define _BSD_SOURCE
#endif

#if !defined(_GNU_SOURCE) && !defined(_BSD_SOURCE) && !defined(__APPLE__) && \
    !defined(_POSIX_C_SOURCE)
# define _POSIX_C_SOURCE 200809L
#endif

#include <errno.h>
#include <stddef.h>
#include <stdint.h>
#include <sys/stat.h>

#include "sqlite3.h"

typedef int (*codesage_fstat_fn)(int, struct stat *);

static codesage_fstat_fn codesage_orig_fstat = NULL;
static _Thread_local int codesage_capture_active = 0;
static _Thread_local int codesage_captured = 0;
static _Thread_local uint64_t codesage_captured_dev = 0;
static _Thread_local uint64_t codesage_captured_ino = 0;

static int codesage_capture_fstat(int fd, struct stat *buf) {
    int rc = codesage_orig_fstat(fd, buf);
    if (rc == 0 && codesage_capture_active && fd >= 0) {
        int saved_errno = errno;
        struct stat local_st;
        if (fstat(fd, &local_st) == 0) {
            codesage_captured_dev = (uint64_t)local_st.st_dev;
            codesage_captured_ino = (uint64_t)local_st.st_ino;
            codesage_captured = 1;
        }
        errno = saved_errno;
    }
    return rc;
}

__attribute__((constructor, used)) static void codesage_install_sqlite_fstat_hook(void) {
    if (sqlite3_initialize() != SQLITE_OK) {
        return;
    }
    sqlite3_vfs *vfs = sqlite3_vfs_find(NULL);
    if (vfs == NULL || vfs->iVersion < 3 || vfs->xGetSystemCall == NULL ||
        vfs->xSetSystemCall == NULL) {
        return;
    }
    sqlite3_syscall_ptr orig = vfs->xGetSystemCall(vfs, "fstat");
    if (orig == NULL || orig == (sqlite3_syscall_ptr)codesage_capture_fstat) {
        return;
    }
    codesage_orig_fstat = (codesage_fstat_fn)orig;
    if (vfs->xSetSystemCall(
            vfs,
            "fstat",
            (sqlite3_syscall_ptr)codesage_capture_fstat
        ) != SQLITE_OK) {
        codesage_orig_fstat = NULL;
    }
}

int codesage_sqlite_main_file_identity(
    void *db_ptr,
    uint64_t *out_dev,
    uint64_t *out_ino
) {
    if (db_ptr == NULL || out_dev == NULL || out_ino == NULL ||
        codesage_orig_fstat == NULL) {
        return 0;
    }
    sqlite3 *db = (sqlite3 *)db_ptr;
    sqlite3_file *file = NULL;
    if (sqlite3_file_control(db, "main", SQLITE_FCNTL_FILE_POINTER, &file) != SQLITE_OK) {
        return 0;
    }
    if (file == NULL || file->pMethods == NULL || file->pMethods->xFileSize == NULL) {
        return 0;
    }
    sqlite3_int64 size = 0;
    codesage_captured = 0;
    codesage_capture_active = 1;
    int rc = file->pMethods->xFileSize(file, &size);
    codesage_capture_active = 0;
    if (rc != SQLITE_OK || !codesage_captured) {
        return 0;
    }
    *out_dev = codesage_captured_dev;
    *out_ino = codesage_captured_ino;
    return 1;
}
