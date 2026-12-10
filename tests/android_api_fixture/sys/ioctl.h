#pragma once
#define _IOWR(t,n,s) ((3UL<<30)|(sizeof(s)<<16)|((t)<<8)|(n))
#define _IOW(t,n,s) ((1UL<<30)|(sizeof(s)<<16)|((t)<<8)|(n))
extern "C" int ioctl(int,unsigned long,...);
