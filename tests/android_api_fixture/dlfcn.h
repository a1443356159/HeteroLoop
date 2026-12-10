#pragma once
// Declarations for Windows-host syntax checks only; never linked or shipped.
#define RTLD_NOW 2
#define RTLD_LOCAL 0
extern "C" {void * dlopen(const char *,int);void * dlsym(void *,const char *);int dlclose(void *);}
