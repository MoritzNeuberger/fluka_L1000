*
*=== source ===========================================================*
*
      SUBROUTINE SOURCE ( NOMORE )

      INCLUDE 'dblprc.inc'
      INCLUDE 'dimpar.inc'
      INCLUDE 'iounit.inc'
      INCLUDE 'beamcm.inc'
      INCLUDE 'fheavy.inc'
      INCLUDE 'flkstk.inc'
      INCLUDE 'ioiocm.inc'
      INCLUDE 'ltclcm.inc'
      INCLUDE 'paprop.inc'
      INCLUDE 'sourcm.inc'
      INCLUDE 'sumcou.inc'

      LOGICAL LFIRST, LOPEN
      INTEGER LUNSRC
      INTEGER MUS_EVT, MUS_CODE
      INTEGER IONID, IDISC, ISPR
      DOUBLE PRECISION MUS_EKIN, MUS_X, MUS_Y, MUS_Z
      DOUBLE PRECISION MUS_U, MUS_V, MUS_W, DNORM
      CHARACTER*512 LINE
      CHARACTER*512 MUSUN_PATH

      SAVE LFIRST, LOPEN, LUNSRC
      SAVE MUSUN_PATH

      DATA LFIRST / .TRUE. /
      DATA LOPEN / .FALSE. /
      DATA LUNSRC / 99 /
      NOMORE = 0

*  +-------------------------------------------------------------------*
*  |  First call initialisations.  Anything logged here runs once; a
*  |  WRITE on every call inflates the .out to megabytes per event.
*  The MUSUN file comes from the environment, not from a DATA statement.  That way one
*  executable serves every job, instead of 1002 builds of 97 MB each.
      IF ( LFIRST ) THEN
         CALL GETENV ( 'MUSUN_FILE', MUSUN_PATH )
         TKESUM = ZERZER
         LFIRST = .FALSE.
         LUSSRC = .TRUE.
         WRITE (LUNOUT,'(A,A)') ' SOURCE: MUSUN file = ', MUSUN_PATH
      END IF

      IF ( .NOT. LOPEN ) THEN
         OPEN ( UNIT = LUNSRC, FILE = MUSUN_PATH,
     &          STATUS = 'OLD', FORM = 'FORMATTED', ERR = 900 )
         LOPEN = .TRUE.
      END IF

 100  CONTINUE
      READ (LUNSRC,'(A)',END=800) LINE
      IF ( LINE .EQ. ' ' ) GOTO 100

      READ (LINE,*,ERR=100) MUS_EVT, MUS_CODE, MUS_EKIN,
     &                      MUS_X, MUS_Y, MUS_Z, MUS_U, MUS_V, MUS_W
     
      IF ( MUS_CODE .NE. 10 .AND. MUS_CODE .NE. 11 ) GOTO 100

*  MUSUN writes the direction cosines with 6 decimals (format 3f10.6),
*  so the norm is only unity to ~1E-6.  FLUKA requires an exact unit
*  vector in TXFLK/TYFLK/TZFLK.
      DNORM = SQRT ( MUS_U * MUS_U + MUS_V * MUS_V + MUS_W * MUS_W )
      IF ( DNORM .LE. ZERZER ) GOTO 100
      MUS_U = MUS_U / DNORM
      MUS_V = MUS_V / DNORM
      MUS_W = MUS_W / DNORM

*  Push one source particle to the stack.
      NPFLKA = NPFLKA + 1
      WTFLK  (NPFLKA) = ONEONE
      WEIPRI = WEIPRI + WTFLK (NPFLKA)

      IONID = MUS_CODE
      ILOFLK (NPFLKA) = MUS_CODE
      LRADDC (NPFLKA) = .FALSE.
      IGROUP (NPFLKA) = 0
      IRDAZM (NPFLKA) = 0
      TKEFLK (NPFLKA) = MAX ( MUS_EKIN, ZERZER )
      PMOFLK (NPFLKA) = SQRT ( TKEFLK (NPFLKA) *
     &                         ( TKEFLK (NPFLKA) + TWOTWO * AM (IONID) ) )
      LFRPHN (NPFLKA) = .FALSE.

*  Standard stack fields.
      LOFLK  (NPFLKA) = 1
      LOUSE  (NPFLKA) = 0
      KCHFLK (NPFLKA) = 0
      ECRFLK (NPFLKA) = ZERZER
      INFSTK (NPFLKA) = 0
      LNFSTK (NPFLKA) = 0
      ANFSTK (NPFLKA) = ZERZER
      IPRSTK (NPFLKA) = 0
      EKPSTK (NPFLKA) = ZERZER

      DO 200 ISPR = 1, MKBMX1
         SPAREK (ISPR,NPFLKA) = ZERZER
 200  CONTINUE

      DO 300 ISPR = 1, MKBMX2
         ISPARK (ISPR,NPFLKA) = 0
 300  CONTINUE

      ISPARK (MKBMX2,NPFLKA) = NPFLKA
      NPARMA = NPARMA + 1
      NUMPAR (NPFLKA) = NPARMA
      NEVENT (NPFLKA) = 0
      DFNEAR (NPFLKA) = +ZERZER
      AKNSHR (NPFLKA) = -TWOTWO
      AGESTK (NPFLKA) = +ZERZER

      TXFLK  (NPFLKA) = MUS_U
      TYFLK  (NPFLKA) = MUS_V
      TZFLK  (NPFLKA) = MUS_W

      TXPOL  (NPFLKA) = -TWOTWO
      TYPOL  (NPFLKA) = +ZERZER
      TZPOL  (NPFLKA) = +ZERZER

*  MUSUN columns 4-6 are cm (musun-gs writes 3f8.1 in cm) and the deck
*  generated from the GDML is in cm, so no scaling and no offset: the
*  primaries land in the same place as in the remage cross-check.
      XFLK   (NPFLKA) = MUS_X
      YFLK   (NPFLKA) = MUS_Y
      ZFLK   (NPFLKA) = MUS_Z

      TKESUM = TKESUM +
     &         ( TKEFLK (NPFLKA) + AMDISC (ILOFLK(NPFLKA)) ) * WTFLK (NPFLKA)

      RADDLY (NPFLKA) = ZERZER
      CALL GEOCRS ( TXFLK (NPFLKA), TYFLK (NPFLKA), TZFLK (NPFLKA) )
      CALL GEOREG ( XFLK  (NPFLKA), YFLK  (NPFLKA), ZFLK  (NPFLKA),
     &              NRGFLK(NPFLKA), IDISC )
      CALL GEOHSM ( NHSPNT (NPFLKA), 1, -11, MLATTC )
      NLATTC (NPFLKA) = MLATTC
      CMPATH (NPFLKA) = ZERZER
      CALL SOEVSV
      RETURN

 800  CONTINUE
      NOMORE = 1
      IF ( LOPEN ) THEN
         CLOSE ( LUNSRC )
         LOPEN = .FALSE.
      END IF
      RETURN

 900  CONTINUE
      WRITE (LUNOUT,'(A)') ' SOURCE: could not open MUSUN file.'
      WRITE (LUNOUT,'(A,A)') ' SOURCE: path=', MUSUN_PATH
      NOMORE = 1
      RETURN
*=== End of subroutine Source =========================================*
      END
