#pragma once
#include <cstddef>
#define PROT_READ 1
#define PROT_WRITE 2
#define MAP_SHARED 1
#define MAP_FAILED reinterpret_cast<void *>(-1)
extern "C" {void * mmap(void *,size_t,int,int,int,long);int munmap(void *,size_t);}
