#pragma once
#include <cstddef>
struct sockaddr {unsigned short sa_family;char sa_data[14];};
#define AF_UNIX 1
#define SOCK_DGRAM 2
#define MSG_DONTWAIT 0x40
extern "C" {int socket(int,int,int);int bind(int,const sockaddr *,unsigned);ptrdiff_t recv(int,void *,size_t,int);}
