"""Python loads this by itself in every process of the app (PYTHONPATH). A name is looked up as IPv4, and as IPv6 only
when it has no IPv4 address. When the IPv4 half of a lookup fails, that is an error and it's looked up again the next
time: before, the IPv6 half alone went on, Comet remembered it for 5 minutes, and on the Pi it led nowhere."""
import socket

_look = socket.getaddrinfo
NO_IPV4 = tuple(getattr(socket, n) for n in ('EAI_NODATA', 'EAI_NONAME', 'EAI_ADDRFAMILY') if hasattr(socket, n))


def getaddrinfo(host, port, family=0, type=0, proto=0, flags=0):
    if host and family == socket.AF_UNSPEC:
        try:
            return _look(host, port, socket.AF_INET, type, proto, flags)
        except socket.gaierror as e:
            if e.errno not in NO_IPV4:
                raise
    return _look(host, port, family, type, proto, flags)


socket.getaddrinfo = getaddrinfo
