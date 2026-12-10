#pragma once
#include <fcntl.h>
#ifndef O_CLOEXEC
#define O_CLOEXEC 02000000
#endif
#ifndef O_NONBLOCK
#define O_NONBLOCK 04000
#endif
#define F_SETFL 4
#define F_SETFD 2
#define FD_CLOEXEC 1
extern "C" int fcntl(int,int,...);
